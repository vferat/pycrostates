from unittest.mock import patch

import mne
import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib import pyplot as plt
from numpy.testing import assert_allclose, assert_array_equal

from pycrostates.viz import plot_epoch_segmentation, plot_raw_segmentation

folder = mne.datasets.testing.data_path() / "MEG" / "sample"
fname = folder / "sample_audvis_trunc_raw.fif"
raw = mne.io.read_raw(fname, preload=False)
raw.pick_types(eeg=True).crop(tmin=0, tmax=10, include_tmax=True)
raw.load_data().filter(1, 40)
events = mne.make_fixed_length_events(raw, duration=1)
epochs = mne.Epochs(raw, events, tmin=0, tmax=0.5, baseline=None, preload=True)


def test_plot_raw_segmentation():
    """Test segmentation plots for raw."""
    n_clusters = 4
    labels = np.random.choice([-1, 0, 1, 2, 3], raw.times.size)

    plot_raw_segmentation(labels, raw, n_clusters)

    # provide ax
    f, ax = plt.subplots(1, 1)
    plot_raw_segmentation(labels, raw, n_clusters, axes=ax)

    # provide cbar_ax
    f, cbar_ax = plt.subplots(1, 1)
    plot_raw_segmentation(labels, raw, n_clusters, cbar_axes=cbar_ax)

    # provide ax and cbar_ax
    f, axes = plt.subplots(1, 2)
    plot_raw_segmentation(labels, raw, n_clusters, axes=axes[0], cbar_axes=axes[1])

    # provide cmap
    plot_raw_segmentation(labels, raw, n_clusters, cmap="plasma")


def test_plot_epoch_segmentation():
    """Test segmentation plots for epochs."""
    n_clusters = 4
    labels = np.random.choice([-1, 0, 1, 2, 3], (len(epochs), epochs.times.size))

    plot_epoch_segmentation(labels, epochs, n_clusters)

    # provide ax
    f, ax = plt.subplots(1, 1)
    plot_epoch_segmentation(labels, epochs, n_clusters, axes=ax)

    # provide cbar_ax
    f, cbar_ax = plt.subplots(1, 1)
    plot_epoch_segmentation(labels, epochs, n_clusters, cbar_axes=cbar_ax)

    # provide ax and cbar_ax
    f, axes = plt.subplots(1, 2)
    plot_epoch_segmentation(labels, epochs, n_clusters, axes=axes[0], cbar_axes=axes[1])

    # provide cmap
    plot_epoch_segmentation(labels, epochs, n_clusters, cmap="plasma")


@pytest.mark.parametrize(
    ("n_times", "tmin", "tmax"),
    [
        (4001, None, None),
        (15000, 0.7, 2.2),
        (15000, 25.6, 33.2),
        (15000, 6, 7),
        (15000, 50, None),
    ],
)
def test_plot_raw_segmentation_time_window(n_times, tmin, tmax):
    """Test that the labels are aligned with the data in the plotted window."""
    sfreq = 250.0
    data = np.random.default_rng(0).standard_normal((4, n_times))
    raw = mne.io.RawArray(data, mne.create_info(4, sfreq, "eeg"))
    # state 0 on even samples and state 1 on odd samples
    labels = np.arange(n_times) % 2
    with patch("pycrostates.viz.segmentation._plot_segmentation") as mock:
        mock.return_value = plt.subplots(1, 1)
        plot_raw_segmentation(labels, raw, 2, tmin=tmin, tmax=tmax)
    labels_, gfp, times = mock.call_args.args[:3]
    data, expected_times = raw.get_data(tmin=tmin, tmax=tmax, return_times=True)
    samples = np.round(expected_times * sfreq).astype(int)
    assert_allclose(times, expected_times)
    assert_allclose(gfp, np.std(data, axis=0))
    assert_array_equal(labels_, labels[samples])
    # and the actual plot
    plot_raw_segmentation(labels, raw, 2, tmin=tmin, tmax=tmax)
    plt.close("all")


def test_plot_raw_segmentation_invalid_labels():
    """Test the error raised when labels and raw have different lengths."""
    for n_times in (raw.times.size - 1, raw.times.size + 1):
        with pytest.raises(ValueError, match="same number of samples"):
            plot_raw_segmentation(np.zeros(n_times, dtype=int), raw, 4)


@pytest.mark.parametrize("cmap", ["RdBu", colormaps["jet"], "viridis"])
def test_plot_segmentation_cmap(cmap):
    """Test that both types of matplotlib colormaps are supported."""
    n_clusters = 4
    expected = colormaps[cmap] if isinstance(cmap, str) else cmap
    expected = expected.resampled(n_clusters + 1)(np.arange(n_clusters + 1))
    labels = np.arange(raw.times.size) // 20 % (n_clusters + 1) - 1
    fig = plot_raw_segmentation(labels, raw, n_clusters, cmap=cmap)
    colors = [elt.get_facecolor()[0] for elt in fig.axes[0].collections]
    assert_allclose(colors, expected)
    labels = np.zeros((len(epochs), epochs.times.size), dtype=int)
    plot_epoch_segmentation(labels, epochs, n_clusters, cmap=cmap)
    plt.close("all")
