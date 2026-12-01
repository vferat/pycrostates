"""Test staticmethod from base cluster class."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_allclose
from mne import create_info
from mne.io import RawArray

from pycrostates.cluster import ModKMeans
from pycrostates.cluster._base import _BaseCluster


# pylint: disable=protected-access
def test_check_n_clusters():
    """Test the checker for n_clusters argument."""
    n_clusters = _BaseCluster._check_n_clusters(1)
    assert n_clusters == 1
    with pytest.raises(TypeError, match="'n_clusters' must be an instance of"):
        _BaseCluster._check_n_clusters(True)
    with pytest.raises(
        ValueError, match="number of clusters must be a positive integer"
    ):
        _BaseCluster._check_n_clusters(-101)


def test_reject_edge_segments():
    """Test method rejecting edge segments."""
    segmentation = np.array([1, 1, 2, 3, 2, 2, 3, 4, 4])
    segmentation = _BaseCluster._reject_edge_segments(segmentation)
    assert ([-1, -1, 2, 3, 2, 2, 3, -1, -1] == segmentation).all()

    segmentation = np.array([0, 1, 2, 3, 2, 2, 3, 0, 4])
    segmentation = _BaseCluster._reject_edge_segments(segmentation)
    assert ([-1, 1, 2, 3, 2, 2, 3, 0, -1] == segmentation).all()


def test_reject_short_segments_basic():
    """Test method rejecting short segments."""
    segmentation = [0, 0, 1, 1, 1, 3, 3, 3, 1, 2, 2, 2, 2]
    data = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 3, 4, 0.5, 0.8, 1, 1, 1],
            [3, 3, 3, 3, 3, 3, 3, 6, 4, 5, 2, 2, 2],
        ]
    )
    segmentation = _BaseCluster._reject_short_segments_basic(segmentation, data, 3)
    # solo 1 should turn to 2; initial 0 should not change
    assert [0, 0, 1, 1, 1, 3, 3, 3, 2, 2, 2, 2, 2] == segmentation

    # duet, same correlation
    segmentation = [0, 0, 1, 1, 1, 3, 3, 3, 1, 1, 2, 2, 2, 2]
    data = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 3, 2.5, 0.5, 0.5, 2.5, 1, 1, 1],
            [3, 3, 3, 3, 3, 3, 3, 6, 4, 4, 6, 2, 2, 2],
        ]
    )
    segmentation = _BaseCluster._reject_short_segments_basic(segmentation, data, 3)
    assert [0, 0, 1, 1, 1, 3, 3, 3, 3, 2, 2, 2, 2, 2] == segmentation

    # singleton, same correlation
    segmentation = [0, 0, 1, 1, 1, 3, 3, 3, 1, 2, 2, 2, 2]
    data = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2, 3, 2.5, 0.5, 2.5, 1, 1, 1],
            [3, 3, 3, 3, 3, 3, 3, 6, 4, 6, 2, 2, 2],
        ]
    )
    segmentation = _BaseCluster._reject_short_segments_basic(segmentation, data, 3)
    assert [0, 0, 1, 1, 1, 3, 3, 3, 3, 2, 2, 2, 2] == segmentation


def test_reject_short_segments_ranked():
    """Test method rejecting short segments."""
    segmentation = [0, 0, 1, 1, 1, 3, 3, 3, 1, 2, 2, 2, 2]
    cluster_centers = np.array(
        [
            [2, 1, 1, 1],
            [1, 2, 1, 1],
            [1, 2, 1.1, 1.1],
            [1, 1, 1, 2],
        ]
    )
    data = cluster_centers[segmentation].T  # (n_channels, n_samples)

    segmentation = _BaseCluster._reject_short_segments_ranked(
        segmentation, data, cluster_centers, 3
    )
    # solo 1 is closer to map 2 than to map 3; initial 0 should not change
    assert_array_equal(segmentation, [0, 0, 1, 1, 1, 3, 3, 3, 2, 2, 2, 2, 2])


# one-hot maps on 5 channels: |corr| is 1 with itself and 0.25 with the others
_MAPS = np.eye(5)[:4]


def _ranked(segmentation, data, min_segment_length):
    return _BaseCluster._reject_short_segments_ranked(
        np.array(segmentation), data, _MAPS, min_segment_length
    )


def test_reject_short_segments_ranked_order():
    """Test that the shortest segments are rejected first."""
    segmentation = [0] * 5 + [1] * 2 + [2] + [3] * 5
    data = _MAPS[[0] * 5 + [1] * 3 + [3] * 5].T  # singleton 2 looks like map 1
    # ranked: the singleton is merged into the 1 segment, which becomes long enough
    assert_array_equal(_ranked(segmentation, data, 3), [0] * 5 + [1] * 3 + [3] * 5)
    # basic: the 1 segment is processed first, from left to right
    basic = _BaseCluster._reject_short_segments_basic(np.array(segmentation), data, 3)
    assert_array_equal(basic, [0] * 5 + [2] * 3 + [3] * 5)


def test_reject_short_segments_ranked_tie_on_length():
    """Test that equal length segments are ranked by correlation with their map."""
    segmentation = [0] * 4 + [1] + [2] + [3] * 4
    data = _MAPS[[0] * 4 + [1] + [3] + [3] * 4].T.astype(float)
    data[:, 4] += 0.5 * _MAPS[2]  # singleton 1: map 1 with some map 2
    # the singleton 2 correlates the least with its map, it is processed first and
    # merged into 3; then singleton 1 has equal correlation with maps 0 and 3 and
    # goes to the left.
    assert_array_equal(_ranked(segmentation, data, 2), [0] * 5 + [3] * 5)


def test_reject_short_segments_ranked_split():
    """Test the split point of a short segment between 2 labeled neighbours."""
    segmentation = [0] * 4 + [2] * 4 + [1] * 4
    data = _MAPS[[0] * 6 + [1] * 6].T
    assert_array_equal(_ranked(segmentation, data, 5), [0] * 6 + [1] * 6)
    # equivalent splits: the most balanced one is chosen, favoring the left side
    data = _MAPS[[0] * 4 + [0, 1, 0, 1] + [1] * 4].T
    assert_array_equal(_ranked(segmentation, data, 5), [0] * 7 + [1] * 5)
    # singleton with equal correlation goes to the left
    segmentation = [0] * 4 + [2] + [1] * 4
    data = _MAPS[[0] * 4 + [3] + [1] * 4].T
    assert_array_equal(_ranked(segmentation, data, 2), [0] * 5 + [1] * 4)


def test_reject_short_segments_ranked_neighbours():
    """Test short segments with identical or unlabeled neighbours."""
    # identical neighbours: merged
    segmentation = [0] * 4 + [1] * 2 + [0] * 4
    data = _MAPS[segmentation].T
    assert_array_equal(_ranked(segmentation, data, 3), [0] * 10)
    # one unlabeled neighbour: merged in the labeled one, whatever the data
    segmentation = [0] * 4 + [-1] * 3 + [1] * 2 + [2] * 4
    data = _MAPS[[0] * 4 + [3] * 3 + [1] * 2 + [2] * 4].T
    assert_array_equal(_ranked(segmentation, data, 3), [0] * 4 + [-1] * 3 + [2] * 6)
    segmentation = segmentation[::-1]
    data = data[:, ::-1]
    assert_array_equal(_ranked(segmentation, data, 3), [2] * 6 + [-1] * 3 + [0] * 4)
    # two unlabeled neighbours: set to unlabeled
    segmentation = [0] * 3 + [-1] * 2 + [1] + [-1] * 2 + [2] * 3
    data = _MAPS[[0] * 3 + [3] * 2 + [1] + [3] * 2 + [2] * 3].T
    assert_array_equal(_ranked(segmentation, data, 2), [0] * 3 + [-1] * 5 + [2] * 3)


def test_reject_short_segments_ranked_edges():
    """Test that short edge segments and long segments are left untouched."""
    segmentation = [1] + [0] * 4 + [2]
    data = _MAPS[[3] * 6].T
    assert_array_equal(_ranked(segmentation, data, 3), segmentation)
    assert_array_equal(_ranked(segmentation, data, 0), segmentation)
    assert _ranked([], np.zeros((5, 0)), 3).size == 0


def test_reject_segments_short_then_edges():
    """Test that short segments are rejected before the edge segments."""
    # the short 1 segment looks like map 0 and is absorbed by the first segment,
    # which is then rejected as an edge segment of unknown duration.
    segmentation = [0] * 3 + [1] * 2 + [2] * 5 + [3] * 4
    data = _MAPS[[0] * 5 + [2] * 5 + [3] * 4].T
    for method in ("basic", "ranked"):
        out = _BaseCluster._reject_segments(
            np.array(segmentation), data, _MAPS, 3, method, True
        )
        assert_array_equal(out, [-1] * 5 + [2] * 5 + [-1] * 4)
        out = _BaseCluster._reject_segments(
            np.array(segmentation), data, _MAPS, 3, method, False
        )
        assert_array_equal(out, [0] * 5 + [2] * 5 + [3] * 4)


def test_reject_short_segments_invalid_method():
    """Test the dispatcher with an invalid method."""
    with pytest.raises(ValueError, match="Unknown method"):
        _BaseCluster._reject_short_segments(
            np.array([0, 1, 0]), _MAPS[[0, 1, 0]].T, _MAPS, 2, method="101"
        )


def test_smooth_segmentation_splits_on_unlabeled(monkeypatch):
    """Test that smoothing is applied independently on runs split by -1 labels."""
    # "11111222333-1-1111122233" -> sub-segments of length 11 and 9
    labels = np.array(
        [1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, -1, -1, 1, 1, 1, 1, 2, 2, 2, 3, 3]
    )
    n_channels = 3
    data = np.zeros((n_channels, labels.size))
    states = np.zeros((4, n_channels))  # labels go up to 3

    calls = []

    def fake_smooth_segment(data_, states_, labels_, factor, tol, half_window_size):
        calls.append(labels_.copy())
        return np.full(labels_.shape, 99), True

    monkeypatch.setattr(
        _BaseCluster, "_smooth_segment", staticmethod(fake_smooth_segment)
    )

    smoothed, n_unconverged = _BaseCluster._smooth_segmentation(
        data, states, labels, factor=1, tol=1e-4, half_window_size=1
    )
    assert n_unconverged == 0

    # only the 2 unlabeled-free sub-segments are smoothed independently
    assert len(calls) == 2
    assert calls[0].tolist() == labels[:11].tolist()
    assert calls[1].tolist() == labels[13:].tolist()

    expected = labels.copy()
    expected[:11] = 99
    expected[13:] = 99
    assert smoothed.tolist() == expected.tolist()
    # -1 samples are left untouched
    assert (smoothed[11:13] == -1).all()


def test_smooth_segmentation_skips_too_short_subsegments(monkeypatch):
    """Test that sub-segments shorter than the smoothing window are left untouched."""
    labels = np.array([1, 1, 1, -1, -1, 2, 2, 2])
    data = np.zeros((3, labels.size))
    states = np.zeros((3, 3))

    calls = []
    monkeypatch.setattr(
        _BaseCluster,
        "_smooth_segment",
        staticmethod(lambda *args, **kwargs: calls.append(1) or (args[2], True)),
    )

    # half_window_size=2 requires sub-segments of at least 5 samples
    smoothed, _ = _BaseCluster._smooth_segmentation(
        data, states, labels, factor=1, tol=1e-4, half_window_size=2
    )
    assert calls == []
    assert smoothed.tolist() == labels.tolist()


def _cycling_segment():
    """Segment on which the synchronous smoothing update oscillates."""
    rng = np.random.default_rng(125)
    data = rng.standard_normal((8, 10))
    states = rng.standard_normal((2, 8))
    data -= data.mean(axis=0)
    states -= states.mean(axis=1, keepdims=True)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    labels = np.argmax(np.abs(states @ data), axis=0)
    return data, states, labels


def _residual(data, states, labels):
    Ne, Nt = data.shape
    Vvar = np.sum(data * data, axis=0)
    return np.sum(Vvar - np.sum(states[labels].T * data, axis=0) ** 2) / (Nt * (Ne - 1))


def test_smooth_segment_cycle():
    """Test that a 2-cycle stops on the labeling with the lowest residual."""
    data, states, labels = _cycling_segment()
    smoothed, converged = _BaseCluster._smooth_segment(
        data, states, labels, factor=5, tol=10e-6, half_window_size=3
    )
    assert converged
    # one more update moves to the other labeling of the cycle, which fits worse
    other, _ = _BaseCluster._smooth_segment(
        data, states, smoothed, factor=5, tol=10e-6, half_window_size=3, max_iter=1
    )
    assert not np.array_equal(other, smoothed)
    assert _residual(data, states, smoothed) < _residual(data, states, other)


def test_smooth_segment_max_iter():
    """Test that smoothing reports non-convergence after max_iter iterations."""
    data, states, labels = _cycling_segment()
    _, converged = _BaseCluster._smooth_segment(
        data, states, labels, factor=5, tol=10e-6, half_window_size=3, max_iter=1
    )
    assert not converged


def test_smooth_segmentation_counts_unconverged(monkeypatch):
    """Test that samples of non-converged sub-segments are counted."""
    labels = np.array([0, 0, 0, -1, 1, 1, 1, 1, -1, 0, 0, 0])
    data = np.zeros((3, labels.size))
    states = np.zeros((3, 3))
    # only the 4-sample sub-segment does not converge
    monkeypatch.setattr(
        _BaseCluster,
        "_smooth_segment",
        staticmethod(lambda *args, **kwargs: (args[2], args[2].size != 4)),
    )
    _, n_unconverged = _BaseCluster._smooth_segmentation(
        data, states, labels, factor=1, tol=1e-4, half_window_size=1
    )
    assert n_unconverged == 4


def test_warn_unconverged(caplog):
    """Test the warning reporting the share of non-converged samples."""
    _BaseCluster._warn_unconverged(0, 100)
    assert "did not converge" not in caplog.text
    _BaseCluster._warn_unconverged(5, 200)
    assert "did not converge on 5 samples (2.50% of the data)" in caplog.text


@pytest.mark.parametrize("use_template", [False, True])
def test_reorder_clusters_non_involution(use_template):
    """Test that labels follow their cluster center for a non-involutive order."""
    rng = np.random.default_rng(42)
    info = create_info([f"EEG{i}" for i in range(8)], 100.0, "eeg")
    raw = RawArray(rng.standard_normal((8, 300)), info, verbose=False)
    cluster = ModKMeans(n_clusters=4, n_init=5, random_state=42)
    cluster.fit(raw, verbose=False)
    labels_before = cluster.labels_.copy()
    centers_before = cluster.cluster_centers_.copy()

    order = [1, 2, 0, 3]  # 3-cycle where order != order^-1
    if use_template:
        template = cluster.copy()
        template._cluster_centers_ = centers_before[order]
        cluster.reorder_clusters(template=template)
    else:
        cluster.reorder_clusters(order=order)

    assert_allclose(cluster.cluster_centers_, centers_before[order])
    for new_idx, old_idx in enumerate(order):
        assert np.all(cluster.labels_[labels_before == old_idx] == new_idx)
