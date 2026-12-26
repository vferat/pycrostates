"""Test clustering and prediction on simulated data with known maps and labels."""

import numpy as np
import pytest
from mne import Annotations, EpochsArray, create_info
from mne.io import RawArray
from numpy.testing import assert_allclose, assert_array_equal

from pycrostates.cluster import AAHCluster, ModKMeans
from pycrostates.cluster.utils import optimize_order

n_channels = 16
n_clusters = 4
n_times = 600
segment_length = 10
info = create_info([f"EEG{k:02d}" for k in range(n_channels)], 100.0, "eeg")

rng = np.random.default_rng(0)
# orthonormal and average-referenced maps
maps = rng.standard_normal((n_channels, n_clusters))
maps -= maps.mean(axis=0)
maps = np.linalg.qr(maps)[0].T
# segments of 10 samples, each with random amplitudes and polarities
labels = [rng.permutation(n_clusters) for _ in range(15)]
labels = np.concatenate(labels).repeat(segment_length)
amplitudes = rng.uniform(1, 3, n_times) * rng.choice([-1, 1], n_times)
data_clean = maps[labels].T * amplitudes


def _add_noise(sigma, seed):
    """Add average-referenced noise to the simulated data."""
    noise = np.random.default_rng(seed).standard_normal(data_clean.shape)
    return data_clean + sigma * (noise - noise.mean(axis=0))


def _make_raw(data):
    return RawArray(data.copy(), info.copy(), verbose=False)


def _make_epochs(data, n_epochs=6):
    """Cut continuous data into consecutive epochs."""
    data = data.reshape(n_channels, n_epochs, -1).swapaxes(0, 1)
    return EpochsArray(data, info.copy(), verbose=False)


@pytest.fixture
def cluster():
    """AAHCluster fitted on noise-free data, in the order of the simulated maps."""
    cluster = AAHCluster(n_clusters)
    cluster.fit(_make_raw(data_clean))
    order = np.argmax(np.abs(maps @ cluster.cluster_centers_.T), axis=1)
    cluster.reorder_clusters(order=order)
    return cluster


def test_fit(cluster):
    """Test that the simulated maps and labels are recovered."""
    corr = np.abs(np.sum(maps * cluster.cluster_centers_, axis=1))
    assert_allclose(corr, 1)
    assert_array_equal(cluster.labels_, labels)
    assert_allclose(cluster.GEV_, 1)


def test_fit_gev():
    """Test the GEV against its definition, for average-referenced data."""
    data = _add_noise(0.5, seed=1)
    cluster = AAHCluster(n_clusters)
    cluster.fit(_make_raw(data))
    projection = np.sum(cluster.cluster_centers_[cluster.labels_].T * data, axis=0)
    assert 0 < cluster.GEV_ < 1
    assert_allclose(cluster.GEV_, np.sum(projection**2) / np.sum(data**2))


@pytest.mark.parametrize("normalize_input", [False, True])
def test_fit_normalize_input(normalize_input):
    """Test that maps are the first component of the (normalized) samples."""
    data = _add_noise(0.3, seed=2)
    cluster = AAHCluster(n_clusters, normalize_input=normalize_input)
    cluster.fit(_make_raw(data))
    if normalize_input:
        data = data / np.linalg.norm(data, axis=0)
    for k, center in enumerate(cluster.cluster_centers_):
        members = data[:, cluster.labels_ == k]
        first = np.linalg.svd(members, full_matrices=False)[0][:, 0]
        assert_allclose(np.abs(first @ center), 1, rtol=1e-10)


def test_fit_epochs():
    """Test that fitting epochs is the same as fitting the continuous data."""
    data = _add_noise(0.3, seed=3)
    cluster_raw = AAHCluster(n_clusters)
    cluster_raw.fit(_make_raw(data))
    cluster_epochs = AAHCluster(n_clusters)
    cluster_epochs.fit(_make_epochs(data))
    assert_allclose(cluster_epochs.fitted_data, data, atol=1e-10)
    assert_array_equal(cluster_epochs.labels_, cluster_raw.labels_)


def test_fit_tmin_tmax():
    """Test the values, and not only the shape, of the cropped data."""
    cluster = AAHCluster(n_clusters)
    cluster.fit(_make_raw(data_clean), tmin=1, tmax=4)
    expected = _make_raw(data_clean).get_data(tmin=1, tmax=4)
    assert_allclose(cluster.fitted_data, expected, atol=1e-10)


def test_properties_are_copies(cluster):
    """Test that editing a returned array does not change the instance."""
    for name in ("cluster_centers_", "labels_", "fitted_data"):
        expected = getattr(cluster, name).copy()
        getattr(cluster, name)[:] = 101
        assert_array_equal(getattr(cluster, name), expected)


def test_reorder_names(cluster):
    """Test that names follow their map for a non-involutive order."""
    cluster.rename_clusters(new_names=["A", "B", "C", "D"])
    centers = cluster.cluster_centers_
    cluster.reorder_clusters(order=[1, 2, 0, 3])
    segmentation = cluster.predict(_make_raw(data_clean))
    for inst in (cluster, segmentation):
        assert inst.cluster_names == ["B", "C", "A", "D"]
        assert_array_equal(inst.cluster_centers_, centers[[1, 2, 0, 3]])


def test_predict(cluster):
    """Test labels with any reference, map scaling, polarity and channel order."""
    data = _add_noise(0.8, seed=4)
    expected = np.argmax(np.abs(maps @ data), axis=0)
    # maps with different norms and an offset
    centers = maps * np.array([[1], [30], [0.02], [5]]) + 3
    cluster._cluster_centers_ = centers.copy()
    # data with a different reference at each sample and shuffled channels
    rng = np.random.default_rng(5)
    raw = _make_raw(data + 5 * rng.standard_normal(n_times))
    raw.reorder_channels(list(rng.permutation(raw.ch_names)))

    segmentation = cluster.predict(raw, reject_edges=False)
    assert_array_equal(segmentation.labels, expected)
    assert_array_equal(cluster._cluster_centers_, centers)


def test_predict_min_corr(cluster):
    """Test that samples are rejected from their absolute spatial correlation."""
    corr = np.linspace(0.75, 0.999, n_times)
    other = maps[(labels + 1) % n_clusters].T
    data = maps[labels].T * corr + other * np.sqrt(1 - corr**2)
    data *= amplitudes
    expected = np.where(corr < 0.9, -1, labels)
    segmentation = cluster.predict(_make_raw(data), min_corr=0.9, reject_edges=False)
    assert_array_equal(segmentation.labels, expected)
    segmentation = cluster.predict(_make_epochs(data), min_corr=0.9, reject_edges=False)
    assert_array_equal(segmentation.labels.ravel(), expected)


def test_predict_annotations(cluster):
    """Test that exactly the annotated samples, and the edges, are unlabeled."""
    raw = _make_raw(data_clean)
    raw.set_annotations(Annotations(onset=1, duration=2, description="BAD"))
    expected = labels.copy()
    expected[100:300] = -1
    segmentation = cluster.predict(raw, reject_edges=False)
    assert_array_equal(segmentation.labels, expected)

    for start in (0, 90, 300, 590):  # first and last segments of the 2 good spans
        expected[start : start + segment_length] = -1
    segmentation = cluster.predict(raw, reject_edges=True)
    assert_array_equal(segmentation.labels, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"factor": 5, "half_window_size": 3},
        {"min_corr": 0.8},
        {"min_segment_length": 4},
    ],
)
def test_predict_epochs(cluster, kwargs):
    """Test that each epoch is segmented like a continuous recording."""
    epochs = _make_epochs(_add_noise(0.8, seed=6))
    segmentation = cluster.predict(epochs, reject_edges=False, **kwargs)
    for epoch, epoch_labels in zip(
        epochs.get_data(copy=True), segmentation.labels, strict=True
    ):
        expected = cluster.predict(_make_raw(epoch), reject_edges=False, **kwargs)
        assert_array_equal(epoch_labels, expected.labels)


def _smooth(data, states, labels, factor, half_window_size, tol):
    """Smooth labels with explicit loops, see _BaseCluster._smooth_segment."""
    n_states = states.shape[0]
    residuals = np.sum(data**2, axis=0) - (states @ data) ** 2
    samples = np.arange(labels.size)
    dof = labels.size * (data.shape[0] - 1)
    noise = np.sum(residuals[labels, samples]) / dof
    penalties = residuals / (2 * noise * (data.shape[0] - 1))
    previous = 0
    for _ in range(100):
        new_labels = np.empty_like(labels)
        for t in samples:
            window = labels[max(0, t - half_window_size) : t + half_window_size + 1]
            count = np.array([np.sum(window == k) for k in range(n_states)])
            new_labels[t] = np.argmin(penalties[:, t] - factor * count)
        labels = new_labels
        current = np.sum(residuals[labels, samples]) / dof
        if np.abs(current - previous) <= tol * current:
            return labels
        previous = current
    raise RuntimeError("The smoothing did not converge.")


@pytest.mark.parametrize(("factor", "half_window_size"), [(1, 1), (3, 2), (10, 3)])
def test_predict_smoothing(cluster, factor, half_window_size):
    """Test smoothing against an implementation with explicit loops."""
    data = _add_noise(1, seed=7)
    # with samples of very different amplitudes, labels depend on the factor
    data *= np.random.default_rng(9).lognormal(sigma=1.5, size=n_times)
    unsmoothed = np.argmax(np.abs(maps @ data), axis=0)
    expected = _smooth(data, maps, unsmoothed, factor, half_window_size, tol=1e-5)
    assert np.any(expected != unsmoothed)
    # the reference should not matter
    offset = 30 * np.random.default_rng(8).standard_normal(n_times)
    segmentation = cluster.predict(
        _make_raw(data + offset),
        factor=factor,
        half_window_size=half_window_size,
        tol=1e-5,
        reject_edges=False,
    )
    assert_array_equal(segmentation.labels, expected)


def test_smoothing_shortest_segment(cluster):
    """Test that a segment of the size of the window is smoothed."""
    data = maps[[0, 0, 1, 0, 0]].T
    data[:, 2] += 0.95 * maps[0]
    segmentation = cluster.predict(
        _make_raw(data), factor=50, half_window_size=2, reject_edges=False
    )
    assert_array_equal(segmentation.labels, 0)


def test_min_segment_length_keeps_unlabeled(cluster):
    """Test that a short unlabeled segment is not assigned to its neighbors."""
    data = maps[[0] * 8 + [1] * 2 + [0] * 8].T
    data[:, 8:10] += 0.5 * maps[2][:, np.newaxis]
    segmentation = cluster.predict(
        _make_raw(data), min_corr=0.95, min_segment_length=5, reject_edges=False
    )
    assert_array_equal(segmentation.labels, [0] * 8 + [-1] * 2 + [0] * 8)


# With noise-free data, the residual of ModKMeans can be exactly 0. The convergence
# criterion is then never met and the best run is discarded.
data_kmeans = _add_noise(0.01, seed=12)


def _fit_kmeans(inst, n_clusters=n_clusters, n_jobs=1, **kwargs):
    """Fit a ModKMeans with enough initializations to find the best maps."""
    cluster = ModKMeans(n_clusters, n_init=20, random_state=0)
    cluster.fit(inst, n_jobs=n_jobs, **kwargs)
    return cluster


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_kmeans_fit(n_jobs):
    """Test that the simulated maps and labels are recovered by ModKMeans."""
    cluster = _fit_kmeans(_make_raw(data_kmeans), n_jobs=n_jobs)
    corr = np.abs(maps @ cluster.cluster_centers_.T)
    order = np.argmax(corr, axis=1)
    assert_allclose(corr[np.arange(n_clusters), order], 1, atol=1e-3)
    assert_array_equal(cluster.labels_, order[labels])
    assert_allclose(cluster.GEV_, 1, atol=1e-3)


def test_kmeans_fit_definitions():
    """Test labels, GEV and maps of ModKMeans against their definitions."""
    data = _add_noise(0.4, seed=10)
    cluster = _fit_kmeans(_make_raw(data))
    projections = cluster.cluster_centers_ @ data
    assert_array_equal(cluster.labels_, np.argmax(np.abs(projections), axis=0))
    explained = np.sum(projections[cluster.labels_, np.arange(n_times)] ** 2)
    assert 0 < cluster.GEV_ < 1
    assert_allclose(cluster.GEV_, explained / np.sum(data**2))
    for k, center in enumerate(cluster.cluster_centers_):
        members = data[:, cluster.labels_ == k]
        first = np.linalg.svd(members, full_matrices=False)[0][:, 0]
        # the maps are iterative estimates, up to the convergence tolerance
        assert_allclose(np.abs(first @ center), 1, atol=1e-6)


def test_kmeans_fit_epochs():
    """Test that fitting epochs is the same as fitting the continuous data."""
    data = _add_noise(0.4, seed=11)
    cluster_raw = _fit_kmeans(_make_raw(data))
    cluster_epochs = _fit_kmeans(_make_epochs(data))
    assert_allclose(cluster_epochs.fitted_data, data, atol=1e-10)
    assert_array_equal(cluster_epochs.labels_, cluster_raw.labels_)


def test_kmeans_fit_tmin_tmax():
    """Test the values, and not only the shape, of the cropped data."""
    raw = _make_raw(data_kmeans)
    cluster = _fit_kmeans(raw, tmin=1, tmax=4)
    assert_allclose(cluster.fitted_data, raw.get_data(tmin=1, tmax=4), atol=1e-10)


def test_kmeans_fit_null_samples():
    """Test that samples equal to 0 on all channels do not change the maps."""
    data = np.zeros_like(data_kmeans)
    data[:, ::segment_length] = data_kmeans[:, ::segment_length]
    cluster = _fit_kmeans(_make_raw(data))
    corr = np.abs(maps @ cluster.cluster_centers_.T)
    assert_allclose(np.max(corr, axis=1), 1, atol=1e-3)


def test_kmeans_eq_cluster_centers():
    """Test that instances with different maps are not equal."""
    cluster = _fit_kmeans(_make_raw(data_kmeans))
    other = cluster.copy()
    assert cluster == other
    other._cluster_centers_ = other._cluster_centers_[::-1]
    assert cluster != other


def test_optimize_order(cluster):
    """Test the order for a non-involutive permutation with inverted polarities."""
    other = cluster.copy()
    other.reorder_clusters(order=[1, 2, 0, 3])
    other.invert_polarity([True, False, True, False])
    assert_array_equal(optimize_order(other, cluster), [2, 0, 1, 3])


def test_optimize_order_n_clusters(cluster):
    """Test that both instances must have the same number of maps."""
    other = _fit_kmeans(_make_raw(data_kmeans), n_clusters=3)
    with pytest.raises(ValueError, match="same number of cluster centers"):
        optimize_order(other, cluster)
