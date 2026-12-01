from __future__ import annotations  # c.f. PEP 563, PEP 649

import heapq
from abc import ABC, abstractmethod
from copy import copy, deepcopy
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from mne import BaseEpochs, pick_info
from mne._fiff.pick import _picks_to_idx
from mne.annotations import _annotations_starts_stops
from mne.io import BaseRaw
from scipy.signal import convolve2d

from ..segmentation import EpochsSegmentation, RawSegmentation
from ..utils import _corr_vectors
from ..utils._checks import (
    _check_picks_uniqueness,
    _check_reject_by_annotation,
    _check_tmin_tmax,
    _check_type,
    _check_value,
)
from ..utils._docs import fill_doc
from ..utils._logs import logger, verbose
from ..utils.mixin import ChannelsMixin, ContainsMixin, MontageMixin
from ..viz import plot_cluster_centers
from .utils import optimize_order

if TYPE_CHECKING:
    from typing import Any

    from matplotlib.axes import Axes
    from numpy.typing import NDArray

    from .._typing import AxesArray, Picks, ScalarFloatArray, ScalarIntArray
    from ..io import ChData


class _BaseCluster(ABC, ChannelsMixin, ContainsMixin, MontageMixin):
    """Base Class for Microstates Clustering algorithms."""

    @abstractmethod
    def __init__(self):
        self._n_clusters = None
        self._cluster_names = None
        self._cluster_centers_ = None
        self._ignore_polarity = None

        # fit variables
        self._info = None
        self._fitted_data = None
        self._labels_ = None
        self._fitted = False

    def __repr__(self) -> str:  # noqa: D401
        """String representation."""
        name = self.__class__.__name__
        if self.fitted:
            s = f"<{name} | fitted on n = {self.n_clusters} cluster centers>"
        else:
            s = f"<{name} | not fitted>"
        return s

    def _repr_html_(self, caption=None):
        """HTML representation."""
        from ..html_templates import repr_templates_env

        template = repr_templates_env.get_template("BaseCluster.html.jinja")
        if self.fitted:
            n_samples = self._fitted_data.shape[-1]
            ch_types, ch_counts = np.unique(
                self.get_channel_types(), return_counts=True
            )
            ch_repr = [
                f"{ch_count} {ch_type.upper()}"
                for ch_type, ch_count in zip(ch_types, ch_counts, strict=False)
            ]
        else:
            n_samples = None
            ch_repr = None

        return template.render(
            name=self.__class__.__name__,
            n_clusters=self._n_clusters,
            cluster_names=self._cluster_names,
            fitted=self._fitted,
            n_samples=n_samples,
            ch_repr=ch_repr,
        )

    def __eq__(self, other: Any) -> bool:
        """Equality == method."""
        if isinstance(other, _BaseCluster):
            # check fit
            if self._fitted + other._fitted == 0:  # Both False
                raise RuntimeError(
                    "Clustering algorithms must be fitted before using '==' comparison."
                )
            if self._fitted + other._fitted == 1:  # One False
                return False

            attributes = (
                "_n_clusters",
                "_info",
            )

            for attribute in attributes:
                try:
                    attr1 = self.__getattribute__(attribute)
                    attr2 = other.__getattribute__(attribute)
                except AttributeError:
                    return False
                if attr1 != attr2:
                    return False

            array_attributes = (
                "_cluster_centers_",
                "_fitted_data",
                "_labels_",
            )
            for attribute in array_attributes:
                try:
                    attr1 = self.__getattribute__(attribute)
                    attr2 = other.__getattribute__(attribute)
                except AttributeError:
                    return False
                if attr1.shape != attr2.shape:
                    return False
                if not np.allclose(attr1, attr2):
                    return False

            # check cluster names
            assert len(self._cluster_names) == self._n_clusters
            assert len(other._cluster_names) == other._n_clusters
            if self._cluster_names != other._cluster_names:
                logger.warning(
                    "Cluster names differ between both clustering solution. "
                    "Consider using '.rename_clusters' to change the cluster names."
                )

            return True
        else:
            return False

    def __ne__(self, other: Any) -> bool:
        """Different != method."""
        return not self.__eq__(other)

    def copy(
        self,
        deep: bool = True,
    ):
        """Return a copy of the instance.

        Parameters
        ----------
        deep : bool
            If True, `~copy.deepcopy` is used instead of `~copy.copy`.
        """
        if deep:
            return deepcopy(self)
        return copy(self)

    def _check_fit(self):
        """Check if the cluster is fitted."""
        if not self.fitted:
            raise RuntimeError(
                "Clustering algorithm must be fitted before using "
                f"{self.__class__.__name__}"
            )
        # sanity-check
        assert self._cluster_centers_ is not None
        assert self._info is not None
        assert self._fitted_data is not None
        assert self._labels_ is not None

    def _check_unfitted(self):
        """Check if the cluster is unfitted."""
        if self.fitted:
            raise RuntimeError(
                "Clustering algorithm must be unfitted before using "
                f"{self.__class__.__name__}. You can set the property "
                "'.fitted' to False if you want to remove the instance fit."
            )
        # sanity-check
        assert self._cluster_centers_ is None
        assert self._info is None
        assert self._fitted_data is None
        assert self._labels_ is None

    @abstractmethod
    @fill_doc
    @verbose
    def fit(
        self,
        inst: BaseRaw | BaseEpochs | ChData,
        picks: Picks = "eeg",
        tmin: int | float | None = None,
        tmax: int | float | None = None,
        reject_by_annotation: bool = True,
        *,
        verbose: str | None = None,
    ) -> ScalarFloatArray:
        """Compute cluster centers.

        Parameters
        ----------
        inst : Raw | Epochs | ChData
            MNE `~mne.io.Raw`, `~mne.Epochs` or `~pycrostates.io.ChData` object
            from which to extract :term:`cluster centers`.
        picks : str | list | slice | None
            Channels to include. Note that all channels selected must have the same
            type. Slices and lists of integers will be interpreted as channel indices.
            In lists, channel name strings (e.g. ``['Fp1', 'Fp2']``) will pick the given
            channels. Can also be the string values ``“all”`` to pick all channels, or
            ``“data”`` to pick data channels. ``"eeg"`` (default) will pick all eeg
            channels. Note that channels in ``info['bads']`` will be included if their
            names or indices are explicitly provided.
        %(tmin_raw)s
        %(tmax_raw)s
        %(reject_by_annotation_raw)s
        %(verbose)s
        """
        from ..io import ChData, ChInfo

        self._check_unfitted()
        _check_type(inst, (BaseRaw, BaseEpochs, ChData), item_name="inst")
        if isinstance(inst, (BaseRaw | BaseEpochs)):
            tmin, tmax = _check_tmin_tmax(inst, tmin, tmax)
        if isinstance(inst, BaseRaw):
            reject_by_annotation = _check_reject_by_annotation(reject_by_annotation)

        # picks
        picks_bads_inc = _picks_to_idx(inst.info, picks, none="all", exclude=[])
        picks = _picks_to_idx(inst.info, picks, none="all", exclude="bads")
        _check_picks_uniqueness(inst.info, picks)
        ch_not_used = set(picks_bads_inc) - set(picks)
        if len(ch_not_used) != 0:
            if len(ch_not_used) == 1:
                msg = (
                    "The channel %s is set as bad and ignored. To include it, either "
                    "remove it from inst.info['bads'] or provide it explicitly in the "
                    "'picks' argument."
                )
            else:
                msg = (
                    "The channels %s are set as bads and ignored. To include them, "
                    "either remove them from inst.info['bads'] or provide them "
                    "explicitly in the 'picks' argument."
                )
            logger.warning(
                msg, ", ".join(inst.info["ch_names"][k] for k in ch_not_used)
            )
            del msg

        # retrieve numpy array
        kwargs = dict() if isinstance(inst, ChData) else dict(tmin=tmin, tmax=tmax)
        if isinstance(inst, BaseRaw):
            kwargs["reject_by_annotation"] = reject_by_annotation
        data = inst.get_data(picks=picks, **kwargs)
        # reshape if inst is Epochs
        if isinstance(inst, BaseEpochs):
            data = np.swapaxes(data, 0, 1)
            data = data.reshape(data.shape[0], -1)

        # store picks and info
        info = pick_info(inst.info, picks, copy=True)
        if info["bads"] != []:
            if len(info["bads"]) == 1:
                msg = "The channel %s is set as bad and will be used for fitting."
            else:
                msg = "The channels %s are set as bad and will be used for fitting."
            logger.warning(msg, ", ".join(ch_name for ch_name in info["bads"]))
            del msg
        self._info = ChInfo(info=info)
        self._fitted_data = data
        return data

    def rename_clusters(
        self,
        mapping: dict[str, str] | None = None,
        new_names: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Rename the clusters.

        Parameters
        ----------
        mapping : dict
            Mapping from the old names to the new names. The keys are the old names and
            the values are the new names.
        new_names : list | tuple
            1D iterable containing the new cluster names. The length of the iterable
            should match the number of clusters.

        Notes
        -----
        Operates in-place.
        """
        self._check_fit()

        if mapping is not None and new_names is not None:
            raise ValueError("Only one of 'mapping' or 'new_names' must be provided.")

        if mapping is not None:
            _check_type(mapping, (dict,), item_name="mapping")
            for key in mapping:
                _check_value(key, self._cluster_names, item_name="old name")
            for value in mapping.values():
                _check_type(value, (str,), item_name="new name")

        elif new_names is not None:
            _check_type(new_names, (list, tuple), item_name="new_names")
            if len(new_names) != self._n_clusters:
                raise ValueError(
                    "Argument 'new_names' should contain 'n_clusters': "
                    f"{self._n_clusters} elements. Provided '{len(new_names)}'."
                )

            # sanity-check
            assert len(self._cluster_names) == len(new_names)

            # convert to dict
            mapping = {
                old_name: new_names[k] for k, old_name in enumerate(self._cluster_names)
            }

        else:
            logger.warning(
                "Either 'mapping' or 'new_names' should not be 'None' for method "
                "'rename_clusters' to operate."
            )
            return

        self._cluster_names = [
            mapping[name] if name in mapping else name for name in self._cluster_names
        ]

    def reorder_clusters(
        self,
        mapping: dict[int, int] | None = None,
        order: list[int] | tuple[int, ...] | ScalarIntArray | None = None,
        template: _BaseCluster | None = None,
    ) -> None:
        """
        Reorder the clusters of the fitted model.

        Specify one of the following arguments to change the current order:

        * ``mapping``: a dictionary that maps old cluster positions to new positions,
        * ``order``: a 1D iterable containing the new order,
        * ``template``: a fitted clustering algorithm used as a reference to match the
          order.

        Only one argument can be set at a time.

        Parameters
        ----------
        mapping : dict
            Mapping from the old order to the new order.
            key: old position, value: new position.
        order : list of int | tuple of int | array of int
            1D iterable containing the new order. Positions are 0-indexed.
        template : :ref:`cluster`
            Fitted clustering algorithm use as template for ordering optimization. For
            more details about the current implementation, check the
            :func:`pycrostates.cluster.utils.optimize_order` documentation.

        Notes
        -----
        Operates in-place.
        """
        self._check_fit()

        if sum(x is not None for x in (mapping, order, template)) > 1:
            raise ValueError(
                "Only one of 'mapping', 'order' or 'template' must be provided."
            )

        # Mapping
        if mapping is not None:
            _check_type(mapping, (dict,), item_name="mapping")
            valids = tuple(range(self._n_clusters))
            for key in mapping:
                _check_value(key, valids, item_name="old position")
            for value in mapping.values():
                _check_value(value, valids, item_name="new position")

            inverse_mapping = {value: key for key, value in mapping.items()}

            # check uniqueness
            if len(set(mapping.values())) != len(mapping.values()):
                raise ValueError("Position in the new order can not be repeated.")
            # check that a cluster is not moved twice
            for key in mapping:
                if key in mapping.values():
                    raise ValueError(
                        "A position can not be present in both the old and new order. "
                        f"Position '{key}' is mapped to '{mapping[key]}' and position "
                        f"'{inverse_mapping[key]}' is mapped to '{key}'."
                    )

            # convert to list
            order = list(range(self._n_clusters))
            for key, value in mapping.items():
                order[key] = value
                order[value] = key
            # sanity-check
            assert len(set(order)) == self._n_clusters

        # Order
        elif order is not None:
            _check_type(order, (list, tuple, np.ndarray), item_name="order")
            if isinstance(order, np.ndarray) and len(order.shape) != 1:
                raise ValueError(
                    "Argument 'order' should be a 1D iterable and not a "
                    f"{len(order.shape)}D iterable."
                )
            valids = tuple(range(self._n_clusters))
            for elt in order:
                _check_value(elt, valids, item_name="order")
            if len(order) != self._n_clusters:
                raise ValueError(
                    "Argument 'order' should contain 'n_clusters': "
                    f"{self._n_clusters} elements. Provided '{len(order)}'."
                )
            order = list(order)

        # Cluster
        elif template is not None:
            order = optimize_order(self, template)

        else:
            logger.warning(
                "Either 'mapping', 'order' or 'template' should not be 'None' for "
                "method 'reorder_clusters' to operate."
            )
            return

        # re-order
        self._cluster_centers_ = self._cluster_centers_[order]
        self._cluster_names = [self._cluster_names[k] for k in order]
        new_labels = np.full(self._labels_.shape, -1)
        for new_idx, old_idx in enumerate(order):
            new_labels[self._labels_ == old_idx] = new_idx
        self._labels_ = new_labels

    def invert_polarity(
        self,
        invert: bool | list[bool] | tuple[bool, ...] | NDArray[np.bool],
    ) -> None:
        """Invert map polarities.

        Parameters
        ----------
        invert : bool | list of bool | array of bool
            List of bool of length ``n_clusters``.
            True will invert map polarity, while False will have no effect.
            If a `bool` is provided, it is applied to all maps.

        Notes
        -----
        Operates in-place.

        Inverting polarities has no effect on the other steps of the analysis as
        polarity is ignored in the current methodology. This function is only used for
        tuning visualization (i.e. for visual inspection and/or to generate figure for
        an article).
        """
        self._check_fit()

        # Check argument
        invert = _check_type(
            invert, (bool, list, tuple, np.ndarray), item_name="invert"
        )
        if isinstance(invert, bool):
            invert = [invert] * self._n_clusters
        elif isinstance(invert, (list | tuple)):
            for inv in invert:
                _check_type(inv, (bool,), item_name="invert")
        elif isinstance(invert, np.ndarray):
            if len(invert.shape) != 1:
                raise ValueError(
                    "Argument 'invert' should be a 1D iterable and not a "
                    f"{len(invert.shape)}D iterable."
                )
            for inv in invert:
                _check_type(inv, (bool, np.bool_), item_name="invert")
        if len(invert) != self._n_clusters:
            raise ValueError(
                "Argument 'invert' should be either a bool or a list of bools of "
                f"length 'n_clusters' ({self._n_clusters}). The provided "
                f"'invert' length is '{len(invert)}'."
            )

        # Invert maps
        for k, cluster in enumerate(self._cluster_centers_):
            if invert[k]:
                self._cluster_centers_[k] = -cluster

    @fill_doc
    @verbose
    def plot(
        self,
        axes: Axes | AxesArray | None = None,
        show_gradient: bool | None = False,
        gradient_kwargs: dict[str, Any] = {  # noqa: B006
            "color": "black",
            "linestyle": "-",
            "marker": "P",
        },
        *,
        block: bool = False,
        show: bool | None = None,
        verbose: str | None = None,
        **kwargs,
    ):
        """
        Plot cluster centers as topographic maps.

        Parameters
        ----------
        %(axes_topo)s
        show_gradient : bool
            If True, plot a line between channel locations with highest and lowest
            values.
        gradient_kwargs : dict
            Additional keyword arguments passed to :meth:`matplotlib.axes.Axes.plot` to
            plot gradient line.
        %(block)s
        %(show)s
        %(verbose)s
        **kwargs
            Additional keyword arguments are passed to :func:`mne.viz.plot_topomap`.

        Returns
        -------
        f : Figure
            Matplotlib figure containing the topographic plots.
        """
        self._check_fit()
        picks = _picks_to_idx(self._info, "all", none="all", exclude="bads")
        info = pick_info(self._info, picks)
        return plot_cluster_centers(
            self._cluster_centers_,
            info,
            self._cluster_names,
            axes,
            show_gradient=show_gradient,
            gradient_kwargs=gradient_kwargs,
            block=block,
            show=show,
            verbose=verbose,
            **kwargs,
        )

    @abstractmethod
    def save(self, fname: str | Path):
        """Save clustering solution to disk.

        Parameters
        ----------
        fname : path-like
            Path to the ``.fif`` file where the clustering solution is saved.
        """
        self._check_fit()
        _check_type(fname, ("path-like",), "fname")

    @fill_doc
    @verbose
    def predict(
        self,
        inst: BaseRaw | BaseEpochs,
        picks: Picks = None,
        min_corr: float | None = None,
        factor: int = 0,
        half_window_size: int = 1,
        tol: int | float = 10e-6,
        min_segment_length: int = 0,
        min_segment_method: str = "basic",
        reject_edges: bool = True,
        reject_by_annotation: bool = True,
        *,
        verbose: str | None = None,
    ):
        r"""Segment `~mne.io.Raw` or `~mne.Epochs` into microstate sequence.

        Segment instance into microstate sequence using the segmentation smoothing
        algorithm\ :footcite:p:`Marqui1995`.

        .. note::
            This method allows several options to alters the segmentation process.
            Pycrostates will always apply the modifications in the following order:

            1. Reject by annotation (``reject_by_annotation``).
            2. Reject samples with low correlation (``min_corr``).
            3. Temporal smoothing (``factor`` and ``half_window_size``).
            4. Minimum segment length rejection (``min_segment_length`` and
               ``min_segment_method``).
            5. Reject first and last segments (``reject_edges``).

            Whenever a step creates ``unlabeled`` samples, these samples will be ignored
            in the next steps.

            Steps 2 to 5 are applied independently on each epoch, or, for raw
            instances, on each block of data between ``BAD`` annotations. The
            boundaries of an epoch or of a block are treated as edges: the segments
            touching them are never rejected for being too short, since their
            duration is unknown, and they are set to ``unlabeled`` by
            ``reject_edges``. As the minimum segment length rejection is applied
            first, a short segment can be merged into an edge segment and be set to
            ``unlabeled`` with it.

            Some of these options can achieve similar goals. More specifically,
            temporal smoothing and minimum segment length rejection are both used to
            reject short, transient artefacts in the segmentation. Therefore,
            it is recommended to use only one of these two.

            Since minimum segment length rejection can reassign timepoints to
            neighboring segments, it is possible that the final segmentation
            contains timepoints with correlation smaller than ``min_corr``.

        .. note::
            The temporal smoothing follows the segmentation smoothing algorithm
            (Table II) of :footcite:t:`Marqui1995`, with 2 deliberate differences:

            - The neighborhood of a sample includes the sample itself, as in the
              Matlab implementation of :footcite:t:`Koenig2011`, while the paper
              excludes it. This favors keeping the current label and makes the
              smoothing more stable.
            - Samples near the edges of a segment are smoothed using a truncated
              window, while the paper leaves the first and last
              ``half_window_size`` samples unchanged. This matters for the short
              segments created by ``min_corr`` and ``reject_by_annotation``.

            If the smoothing oscillates between 2 segmentations, the one that best
            fits the data is kept. A warning is logged if the smoothing does not
            converge on some of the samples.

        Parameters
        ----------
        inst : Raw | Epochs
            MNE `~mne.io.Raw` or `~mne.Epochs` object containing the data to use for
            prediction.
        picks : str | list | slice | None
            Channels to include. Note that all channels selected must have the same
            type. Slices and lists of integers will be interpreted as channel indices.
            In lists, channel name strings (e.g. ``['Fp1', 'Fp2']``) will pick the given
            channels. Can also be the string values ``“all”`` to pick all channels, or
            ``“data”`` to pick data channels. ``None`` (default) will pick all channels
            used during fitting (e.g., ``self.info['ch_names']``). Note that channels in
            ``info['bads']`` will be included if their names or indices are explicitly
            provided.
        min_corr : float | None
            All samples with correlation below this value will be set to
            unlabeled (``-1``).
            If ``None``, the value is set to ``0`` and no rejection is applied.
            Default to ``None``.

            .. versionadded:: 0.7.0
                Before version 0.7.0, the behavior of the function was not to reject
                any sample, which is equivalent to setting ``min_corr`` to
                ``0`` or ``None``.

        factor : int
            Factor used for label smoothing. ``0`` means no smoothing. Default to 0.

            .. versionchanged:: 0.7
                For a given ``factor`` value, the effect on segmentation now
                matches the original Pascual-Marqui :footcite:p:`Marqui1995`
                implementation.
        half_window_size : int
            Number of samples used for the half window size while smoothing labels. The
            half window size is defined as ``window_size = 2 * half_window_size + 1``.
            The window includes the current sample. It has no effect if ``factor=0``
            (default). Default to 1.
        tol : float
            Convergence tolerance.
        min_segment_length : int
            Minimum segment length (in samples). If a segment is shorter than this
            value, it will be recursively reasigned to neighbouring segments based on
            absolute spatial correlation.
        min_segment_method : ``'basic'`` | ``'ranked'``
            Method used to reject segments shorter than ``min_segment_length``. It has
            no effect if ``min_segment_length=0`` (default).

            * ``'ranked'``: short segments are processed from shortest to longest
              (ties are broken by lowest mean absolute correlation with their own
              cluster center). Each short segment is split at the single point that
              maximizes the summed absolute spatial correlation of its samples with
              the left and right neighbouring cluster centers. If one neighbour is
              unlabeled (``-1``), the whole segment is merged into the labeled one.
            * ``'basic'``: short segments are processed from left to right. Each
              sample is reassigned to the left or right neighbouring segment based on
              its absolute spatial correlation with the adjacent data samples.

            Default to ``'basic'``.

            .. versionadded:: 0.7.0
        reject_edges : bool
            If ``True``, set first and last segments to unlabeled. For raw instances
            with ``reject_by_annotation``, this applies to the first and last segments
            of each block of data between ``BAD`` annotations.
        %(reject_by_annotation_raw)s
        %(verbose)s

        Returns
        -------
        segmentation : RawSegmentation | EpochsSegmentation
            Microstate sequence derivated from instance data. Timepoints are labeled
            according to cluster centers number: ``0`` for the first center, ``1`` for
            the second, etc.. ``-1`` is used for unlabeled time points.

        References
        ----------
        .. footbibliography::
        """
        # TODO: reject_by_annotation_raw doc probably doesn't match the correct
        # argument types.
        self._check_fit()
        _check_type(inst, (BaseRaw, BaseEpochs), item_name="inst")
        _check_type(factor, ("int",), item_name="factor")
        _check_type(half_window_size, ("int",), item_name="half_window_size")
        _check_type(tol, ("numeric",), item_name="tol")
        _check_type(min_segment_length, ("int",), item_name="min_segment_length")
        _check_value(
            min_segment_method, ("basic", "ranked"), item_name="min_segment_method"
        )
        _check_type(reject_edges, (bool,), item_name="reject_edges")
        _check_type(
            reject_by_annotation,
            (bool, str, None),
            item_name="reject_by_annotation",
        )
        if isinstance(reject_by_annotation, str):
            if reject_by_annotation == "omit":
                reject_by_annotation = True
            else:
                raise ValueError(
                    "Argument 'reject_by_annotation' can be set to 'True', 'False' or "
                    f"'omit' (True). '{reject_by_annotation}' is not supported."
                )
        elif reject_by_annotation is None:
            reject_by_annotation = False

        # warn if bad channels in self._info['bads']
        if self._info["bads"] != []:
            if len(self._info["bads"]) == 1:
                msg = (
                    "The current fit contains bad channel %s which will be used for "
                    "prediction."
                )
            else:
                msg = (
                    "The current fit contains bad channels %s which will be used for "
                    "prediction."
                )
            logger.warning(msg, ", ".join(ch_name for ch_name in self._info["bads"]))
            del msg

        # check that the instance as the required channels (good + bads)
        # inst.info must have all the channels that were used for fitting and
        # are saved in self._info
        picks = self._info["ch_names"] if picks is None else picks
        picks = _picks_to_idx(inst.info, picks, none="all", exclude="bads")
        info = pick_info(inst.info, sel=picks, copy=True)

        # look for channels used during fit that are missing in the selected
        # channels from instance
        missing_ch = set(self._info["ch_names"]) - set(info["ch_names"])
        # check if the missing channels are present in instance and are not
        # selected by the provided picks
        missing_existing_channel = missing_ch & set(inst.ch_names)
        missing_non_existing_channel = missing_ch - missing_existing_channel

        # error for required channels missing from the provided instance
        if len(missing_non_existing_channel) != 0:
            missing_non_existing_channel = list(missing_non_existing_channel)
            if len(missing_non_existing_channel) == 1:
                msg = (
                    f"The channel {missing_non_existing_channel[0]} was used "
                    "during fitting but is missing from the provided instance."
                )
            else:
                msg = (
                    f"The channels {missing_non_existing_channel} were used "
                    "during fitting but are missing from the provided instance."
                )
            raise ValueError(msg)

        # error for required channels not picked from the provided instance
        if len(missing_existing_channel) != 0:
            missing_existing_channel = list(missing_existing_channel)
            if len(missing_existing_channel) == 1:
                msg = (
                    f"The channel {missing_existing_channel[0]} is required to predict "
                    "because it was included during fitting. The provided 'picks' "
                    f"argument does not select {missing_existing_channel[0]}. To "
                    "include it, either remove it from inst.info['bads'] or provide "
                    "its name or indice explicitly in the 'picks' argument."
                )
            else:
                msg = (
                    f"The channels {missing_existing_channel} are required to predict "
                    "because they were included during fitting. The provided 'picks' "
                    f"argument does not select {missing_existing_channel}. To include "
                    "then, either remove them from inst.info['bads'] or provide their "
                    "names or indices explicitly in the 'picks' argument."
                )
            raise ValueError(msg)

        # unused channel(s), present in inst.info but not present in self._info
        unused_ch = set(info["ch_names"]) - set(self._info["ch_names"])
        if len(unused_ch) != 0:
            if len(unused_ch) == 1:
                msg = (
                    "The provided instance and the 'picks' argument results in the "
                    "selection of %s which was not used during fitting. Thus, it will "
                    "not be used for prediction."
                )
            else:
                msg = (
                    "The provided instance and the 'picks' argument results in the "
                    "selection of %s which were not used during fitting. Thus, they "
                    "will not be used for prediction."
                )
            logger.warning(msg, ", ".join(ch_name for ch_name in unused_ch))
            del msg

        # check and warn if bad channels have been selected
        if len(info["bads"]) != 0:
            if len(info["bads"]) == 1:
                msg = (
                    "The channel %s is set as bad in the instance but was selected. It "
                    "will be used for prediction."
                )
            else:
                msg = (
                    "The channels %s are set as bad in the instance but were selected. "
                    "They will be used for prediction."
                )
            logger.warning(msg, ", ".join(ch_name for ch_name in info["bads"]))
            del msg

        # the check before made sure the instance and self had the same channel
        # selected for both the fitting and the prediction. To ensure the same
        # pick order between self and instance, we use self._info["ch_names"].
        picks_data = _picks_to_idx(
            inst.info, self._info["ch_names"], none="all", exclude=[]
        )

        # minimum correlation
        _check_type(
            min_corr,
            (
                "numeric",
                None,
            ),
            item_name="min_corr",
        )
        if min_corr is None:
            min_corr = 0
        if not 0 <= min_corr < 1:
            raise ValueError("'min_corr' must be 0 <= min_corr < 1.")

        # logging messages
        if min_corr < 1:
            logger.info(
                "Rejecting samples with correlation below %.2f %% (min_corr).",
                min_corr * 100,
            )
        if factor == 0:
            logger.info("Segmenting data without smoothing.")
        else:
            logger.info(
                "Segmenting data with factor %s and effective smoothing window size: "
                "%.4f (s).",
                factor,
                (2 * half_window_size + 1) / inst.info["sfreq"],
            )
        if min_segment_length > 0:
            logger.info(
                "Rejecting segments shorter than %.4f (ms).",
                min_segment_length / inst.info["sfreq"],
            )
        if reject_edges:
            logger.info("Rejecting first and last segments.")

        if isinstance(inst, BaseRaw):
            segmentation = self._predict_raw(
                inst,
                picks_data,
                min_corr,
                factor,
                tol,
                half_window_size,
                min_segment_length,
                min_segment_method,
                reject_edges,
                reject_by_annotation,
            )
        elif isinstance(inst, BaseEpochs):
            segmentation = self._predict_epochs(
                inst,
                picks_data,
                min_corr,
                factor,
                tol,
                half_window_size,
                min_segment_length,
                min_segment_method,
                reject_edges,
            )
        return segmentation

    def _predict_raw(
        self,
        raw: BaseRaw,
        picks_data: ScalarIntArray,
        min_corr: float,
        factor: int,
        tol: int | float,
        half_window_size: int,
        min_segment_length: int,
        min_segment_method: str,
        reject_edges: bool,
        reject_by_annotation: bool,
    ) -> RawSegmentation:
        """Create segmentation for raw."""
        predict_parameters = {
            "factor": factor,
            "min_corr": min_corr,
            "tol": tol,
            "half_window_size": half_window_size,
            "min_segment_length": min_segment_length,
            "min_segment_method": min_segment_method,
            "reject_edges": reject_edges,
            "reject_by_annotation": reject_by_annotation,
        }

        # retrieve data for picks
        data = raw.get_data(picks=picks_data)
        # retrieve cluster_centers_ for picks
        cluster_centers_ = deepcopy(self._cluster_centers_)

        if reject_by_annotation:
            # retrieve onsets/ends for BAD annotations
            onsets, ends = _annotations_starts_stops(raw, ["BAD"], invert=True)
            segmentation = np.full(data.shape[-1], -1)
            n_unconverged = 0

            for onset, end in zip(onsets, ends, strict=False):
                # small segments can't be smoothed
                if factor != 0 and end - onset < 2 * half_window_size + 1:
                    continue

                # each good block is processed independently: the BAD boundaries
                # are treated as the edges of the recording.
                data_ = data[:, onset:end]
                segment, n = _BaseCluster._segment(
                    data_, cluster_centers_, min_corr, factor, tol, half_window_size
                )
                n_unconverged += n
                segmentation[onset:end] = _BaseCluster._reject_segments(
                    segment,
                    data_,
                    cluster_centers_,
                    min_segment_length,
                    min_segment_method,
                    reject_edges,
                )

        else:
            segmentation, n_unconverged = _BaseCluster._segment(
                data, cluster_centers_, min_corr, factor, tol, half_window_size
            )
            segmentation = _BaseCluster._reject_segments(
                segmentation,
                data,
                cluster_centers_,
                min_segment_length,
                min_segment_method,
                reject_edges,
            )
        _BaseCluster._warn_unconverged(n_unconverged, segmentation.size)

        # Provide properties to copy the arrays
        return RawSegmentation(
            labels=segmentation,
            inst=raw.copy().pick(picks_data),
            cluster_centers_=self.cluster_centers_,
            cluster_names=self.cluster_names,
            predict_parameters=predict_parameters,
        )

    def _predict_epochs(
        self,
        epochs: BaseEpochs,
        picks_data: ScalarIntArray,
        min_corr: float,
        factor: int,
        tol: int | float,
        half_window_size: int,
        min_segment_length: int,
        min_segment_method: str,
        reject_edges: bool,
    ) -> EpochsSegmentation:
        """Create segmentation for epochs."""
        predict_parameters = {
            "factor": factor,
            "min_corr": min_corr,
            "tol": tol,
            "half_window_size": half_window_size,
            "min_segment_length": min_segment_length,
            "min_segment_method": min_segment_method,
            "reject_edges": reject_edges,
        }

        # retrieve data for picks
        data = epochs.get_data(picks=picks_data)
        # retrieve cluster_centers_ for picks
        cluster_centers_ = deepcopy(self._cluster_centers_)

        segments = []
        n_unconverged = 0
        for epoch_data in data:
            segment, n = _BaseCluster._segment(
                epoch_data, cluster_centers_, min_corr, factor, tol, half_window_size
            )
            n_unconverged += n
            segments.append(
                _BaseCluster._reject_segments(
                    segment,
                    epoch_data,
                    cluster_centers_,
                    min_segment_length,
                    min_segment_method,
                    reject_edges,
                )
            )
        _BaseCluster._warn_unconverged(n_unconverged, data.shape[0] * data.shape[-1])

        # Provide properties to copy the arrays
        return EpochsSegmentation(
            labels=np.array(segments),
            inst=epochs.copy().pick(picks_data),
            cluster_centers_=self.cluster_centers_,
            cluster_names=self.cluster_names,
            predict_parameters=predict_parameters,
        )

    # --------------------------------------------------------------------
    @staticmethod
    def _segment(
        data: ScalarFloatArray,
        states: ScalarFloatArray,
        min_corr: float,
        factor: int,
        tol: int | float,
        half_window_size: int,
    ) -> tuple[ScalarIntArray, int]:
        """Create segmentation.

        The data is average-referenced without per-sample scaling and the maps are
        L2-normalized, as in :footcite:t:`Marqui1995`. Must operate on a copy of
        data and states. Returns the labels and the number of samples on which the
        smoothing did not converge.

        References
        ----------
        .. footbibliography::
        """
        data -= np.mean(data, axis=0)
        states -= np.mean(states, axis=1)[:, np.newaxis]
        states /= np.linalg.norm(states, axis=1, keepdims=True)

        # segment
        labels = np.argmax(np.abs(np.dot(states, data)), axis=0)

        # reject low correlation
        corr = np.abs(_corr_vectors(states[labels].T, data))
        labels[corr < min_corr] = -1

        # smooth segmentation
        n_unconverged = 0
        if factor != 0:
            labels, n_unconverged = _BaseCluster._smooth_segmentation(
                data, states, labels, factor, tol, half_window_size
            )

        return labels, n_unconverged

    @staticmethod
    def _smooth_segmentation(
        data: ScalarFloatArray,
        states: ScalarFloatArray,
        labels: ScalarIntArray,
        factor: int,
        tol: int | float,
        half_window_size: int,
    ) -> tuple[ScalarIntArray, int]:
        """Apply smoothing independently on each contiguous run of labeled samples.

        Unlabeled (-1) samples split the sequence into sub-segments (e.g.
        ``11111222333-1-1111122233`` gives ``[11111222333]`` and ``[111122233]``)
        which are smoothed separately and recombined, leaving -1 samples untouched.
        Returns the smoothed labels and the number of samples in sub-segments on
        which the smoothing did not converge.
        """
        smoothed_labels = labels.copy()
        n_unconverged = 0
        boundaries = np.flatnonzero(labels == -1)
        starts = np.r_[0, boundaries + 1]
        ends = np.r_[boundaries, labels.size]
        for start, end in zip(starts, ends, strict=False):
            if end - start >= 2 * half_window_size + 1:
                sl = slice(start, end)
                smoothed_labels[sl], converged = _BaseCluster._smooth_segment(
                    data[:, sl], states, labels[sl], factor, tol, half_window_size
                )
                if not converged:
                    n_unconverged += end - start

        return smoothed_labels, n_unconverged

    @staticmethod
    def _smooth_segment(
        data: ScalarFloatArray,
        states: ScalarFloatArray,
        labels: ScalarIntArray,
        factor: int,
        tol: int | float,
        half_window_size: int,
        max_iter: int = 1000,
    ) -> tuple[ScalarIntArray, bool]:
        """Apply smoothing on a segment containing no -1 labels.

        Adapted from :footcite:p:`Marqui1995` (Table II), with 2 deliberate
        differences:

        - The neighbor count ``Nb`` includes the current sample ``t``, as in
          ``SmoothLabels.m`` from :footcite:t:`Koenig2011`, while the paper excludes
          it. This adds a bonus of ``factor`` to the current label, which dampens
          oscillations of the synchronous update.
        - All samples are updated, using a truncated window near the edges of the
          segment, while the paper keeps the first and last ``half_window_size``
          labels unchanged. This matters for the short segments created by
          ``min_corr``.

        Expects average-referenced data and unit-norm states. Returns the smoothed
        labels and whether the smoothing converged within ``max_iter`` iterations.

        References
        ----------
        .. footbibliography::
        """
        Ne, Nt = data.shape
        Nu = states.shape[0]
        Vvar = np.sum(data * data, axis=0)
        rmat = np.tile(np.arange(0, Nu), (Nt, 1)).T

        w = np.zeros((Nu, Nt))
        w[(rmat == labels)] = 1
        e = np.sum(Vvar - np.sum(np.dot(w.T, states).T * data, axis=0) ** 2) / (
            Nt * (Ne - 1)
        )
        # the window includes the current sample, see docstring
        window = np.ones((1, 2 * half_window_size + 1))

        S0 = 0
        prev_labels = None
        for _ in range(max_iter):
            Nb = convolve2d(w, window, mode="same")
            x = (np.tile(Vvar, (Nu, 1)) - (np.dot(states, data)) ** 2) / (
                2 * e * (Ne - 1)
            ) - factor * Nb
            dlt = np.argmin(x, axis=0)

            # the synchronous update can oscillate between 2 labelings, in which
            # case we keep the one with the lowest residual variance.
            if prev_labels is not None and np.array_equal(dlt, prev_labels):
                Sp = np.sum(
                    Vvar - np.sum(states[prev_labels].T * data, axis=0) ** 2
                ) / (Nt * (Ne - 1))
                if Sp < S0:
                    labels = prev_labels
                break
            prev_labels = labels

            labels = dlt
            w = np.zeros((Nu, Nt))
            w[(rmat == labels)] = 1
            Su = np.sum(Vvar - np.sum(np.dot(w.T, states).T * data, axis=0) ** 2) / (
                Nt * (Ne - 1)
            )
            if np.abs(Su - S0) <= np.abs(tol * Su):
                break
            S0 = Su
        else:
            return labels, False

        return labels, True

    @staticmethod
    def _warn_unconverged(n_unconverged: int, n_samples: int) -> None:
        """Warn if the smoothing did not converge on some of the samples."""
        if n_unconverged == 0:
            return
        logger.warning(
            "Label smoothing did not converge on %i samples (%.2f%% of the data). "
            "The labels from the last iteration are used for these samples.",
            n_unconverged,
            100 * n_unconverged / n_samples,
        )

    @staticmethod
    def _reject_segments(
        segmentation: ScalarIntArray,
        data: ScalarFloatArray,
        cluster_centers: ScalarFloatArray,
        min_segment_length: int,
        min_segment_method: str,
        reject_edges: bool,
    ) -> ScalarIntArray:
        """Reject short segments, then edge segments, on a continuous recording.

        The short segments are rejected first so that the edge segments, whose
        duration is unknown because they are cut, can still absorb their short
        neighbours before being set to unlabeled.
        """
        if 0 < min_segment_length:
            segmentation = _BaseCluster._reject_short_segments(
                segmentation,
                data,
                cluster_centers,
                min_segment_length,
                method=min_segment_method,
            )
        if reject_edges:
            segmentation = _BaseCluster._reject_edge_segments(segmentation)
        return segmentation

    @staticmethod
    def _reject_short_segments(
        segmentation: ScalarIntArray,
        data: ScalarFloatArray,
        cluster_centers: ScalarFloatArray,
        min_segment_length: int,
        method: str,
    ) -> ScalarIntArray:
        """Reject segments that are too short.

        Reject segments that are too short by replacing the labels with the adjacent
        labels based on data correlation.
        """
        if method == "basic":
            return _BaseCluster._reject_short_segments_basic(
                segmentation, data, min_segment_length
            )
        if method == "ranked":
            return _BaseCluster._reject_short_segments_ranked(
                segmentation, data, cluster_centers, min_segment_length
            )
        raise ValueError(
            f"Unknown method '{method}' to reject short segments. "
            "Supported methods are 'basic' and 'ranked'."
        )

    @staticmethod
    def _reject_short_segments_basic(
        segmentation: ScalarIntArray,
        data: ScalarFloatArray,
        min_segment_length: int,
    ) -> ScalarIntArray:
        """Reject segments that are too short.

        Reject segments that are too short by replacing the labels with the adjacent
        labels based on data correlation.
        """
        while True:
            # list all segments
            segments = [list(group) for _, group in groupby(segmentation)]
            idx = 0  # where does the segment start

            for k, segment in enumerate(segments):
                skip_condition = [
                    k in (0, len(segments) - 1),  # ignore edge segments
                    segment[0] == -1,  # ignore segments labelled with 0
                    min_segment_length <= len(segment),  # ignore large segments
                ]
                if any(skip_condition):
                    idx += len(segment)
                    continue

                left = idx
                right = idx + len(segment) - 1
                new_segment = segmentation[left : right + 1]

                while len(new_segment) != 0:
                    # compute correlation left/right side
                    left_corr = np.abs(
                        _corr_vectors(
                            data[:, left - 1].T,
                            data[:, left].T,
                        )
                    )
                    right_corr = np.abs(
                        _corr_vectors(data[:, right].T, data[:, right + 1].T)
                    )

                    if np.abs(right_corr - left_corr) <= 1e-8:
                        # equal corr, try to do both sides
                        if len(new_segment) == 1:
                            # do only one side, left
                            segmentation[left] = segmentation[left - 1]
                            left += 1
                        else:
                            # If equal, do both sides
                            segmentation[right] = segmentation[right + 1]
                            segmentation[left] = segmentation[left - 1]
                            right -= 1
                            left += 1
                    else:
                        if left_corr < right_corr:
                            segmentation[right] = segmentation[right + 1]
                            right -= 1
                        elif right_corr < left_corr:
                            segmentation[left] = segmentation[left - 1]
                            left += 1

                    # crop segment
                    new_segment = segmentation[left : right + 1]

                # segments that were too short might have become long enough,
                # so list them again and check again.
                break
            else:
                break  # stop while loop because all segments are long enough

        return segmentation

    @staticmethod
    def _reject_short_segments_ranked(
        segmentation: ScalarIntArray,
        data: ScalarFloatArray,
        cluster_centers: ScalarFloatArray,
        min_segment_length: int,
    ) -> ScalarIntArray:
        """Reject segments that are too short, from the shortest to the longest.

        Short interior segments are processed from shortest to longest, ties being
        broken by lowest mean absolute correlation with their own cluster center. Each
        one is split at the point maximizing the summed absolute correlation of its
        samples with the left and right neighbouring cluster centers. If only one
        neighbour is labeled, the segment is merged into it.
        """
        segmentation = np.array(segmentation, copy=True)
        n_samples = segmentation.size
        if n_samples == 0 or min_segment_length <= 0:
            return segmentation

        def _find_segments(arr):
            """Return the start, end (inclusive) and label of each segment."""
            cp = np.flatnonzero(np.diff(arr)) + 1
            starts = np.r_[0, cp]
            ends = np.r_[cp, arr.size] - 1
            return starts, ends, arr[starts]

        starts, ends, labels = _find_segments(segmentation)
        lengths = ends - starts + 1
        short = (lengths < min_segment_length) & (labels != -1)
        short[[0, -1]] = False  # edge segments are never rejected
        if not short.any():
            return segmentation

        # Only samples from initially short interior labeled segments can be
        # reassigned: labels are only changed within a rejected segment, so a run
        # containing a sample of a long, edge or unlabeled segment never becomes
        # eligible. The absolute correlation with every cluster center is thus
        # computed once and only for those samples.
        idx = np.flatnonzero(np.repeat(short, lengths))
        pos = np.full(n_samples, -1, dtype=np.intp)
        pos[idx] = np.arange(idx.size)
        x = data[:, idx]
        x = x - np.mean(x, axis=0)
        maps = cluster_centers - np.mean(cluster_centers, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            x /= np.linalg.norm(x, axis=0)
            maps /= np.linalg.norm(maps, axis=1, keepdims=True)
        corr = np.nan_to_num(np.abs(maps @ x))  # (n_clusters, n_short_samples)

        def _best_split(left_corr, right_corr):
            """Number of samples to assign to the left neighbour."""
            n = left_corr.size
            score = (
                np.r_[0, np.cumsum(left_corr)]
                + np.r_[np.cumsum(right_corr[::-1])[::-1], 0]
            )
            # among equivalent splits, pick the most balanced one, favoring left
            candidates = np.flatnonzero(score.max() - 1e-8 <= score)[::-1]
            return candidates[np.argmin(np.abs(2 * candidates - n))]

        # segment store: id -> [start, end (inclusive), label, prev_id, next_id, alive]
        segs = {}
        heap = []

        def _new_segments(seg_starts, seg_ends, seg_labels, prev_id, next_id):
            """Create linked segments and push the eligible ones on the heap."""
            ids = list(range(len(segs), len(segs) + seg_starts.size))
            for k, (sid, s, e, label) in enumerate(
                zip(ids, seg_starts, seg_ends, seg_labels, strict=True)
            ):
                p = ids[k - 1] if 0 < k else prev_id
                n = ids[k + 1] if k < len(ids) - 1 else next_id
                segs[sid] = [s, e, label, p, n, True]
                length = e - s + 1
                if (
                    s != 0
                    and e != n_samples - 1
                    and label != -1
                    and length < min_segment_length
                ):
                    mean_corr = float(np.mean(corr[label, pos[s : e + 1]]))
                    heapq.heappush(heap, (length, mean_corr, s, sid))
            if prev_id is not None:
                segs[prev_id][4] = ids[0]
            if next_id is not None:
                segs[next_id][3] = ids[-1]

        _new_segments(starts, ends, labels, None, None)

        while heap:
            sid = heapq.heappop(heap)[-1]
            if not segs[sid][5]:
                continue  # stale entry
            left, right, _, prev_id, next_id, _ = segs[sid]
            label_left = segs[prev_id][2]
            label_right = segs[next_id][2]

            if label_left == label_right or label_right == -1:
                segmentation[left : right + 1] = label_left
            elif label_left == -1:
                segmentation[left : right + 1] = label_right
            else:
                p = pos[left : right + 1]
                k = _best_split(corr[label_left, p], corr[label_right, p])
                segmentation[left : left + k] = label_left
                segmentation[left + k : right + 1] = label_right

            # local repair over [prev.start, next.end]
            repair_start = segs[prev_id][0]
            repair_end = segs[next_id][1]
            outer_prev = segs[prev_id][3]
            outer_next = segs[next_id][4]
            segs[prev_id][5] = segs[sid][5] = segs[next_id][5] = False  # retire

            r_starts, r_ends, r_labels = _find_segments(
                segmentation[repair_start : repair_end + 1]
            )
            _new_segments(
                repair_start + r_starts,
                repair_start + r_ends,
                r_labels,
                outer_prev,
                outer_next,
            )

        return segmentation

    @staticmethod
    def _reject_edge_segments(segmentation: ScalarIntArray) -> ScalarIntArray:
        """Set the first and last segment as unlabeled (0)."""
        # set first segment to unlabeled
        n = (segmentation != segmentation[0]).argmax()
        segmentation[:n] = -1

        # set last segment to unlabeled
        n = np.flip(segmentation != segmentation[-1]).argmax()
        segmentation[-n:] = -1

        return segmentation

    # --------------------------------------------------------------------
    @property
    def n_clusters(self) -> int:
        """Number of clusters (number of microstates).

        :type: `int`
        """
        return self._n_clusters

    @property
    def info(self):
        """Info instance with the channel information used to fit the instance.

        :type: `~pycrostates.io.ChInfo`
        """
        if self._info is None:
            assert not self._fitted  # sanity-check
            logger.warning("Clustering algorithm has not been fitted.")
            return None
        return self._info

    @property
    def fitted(self) -> bool:
        """Fitted state.

        :type: `bool`
        """
        return self._fitted

    @fitted.setter
    def fitted(self, fitted):
        """Property-setter used to reset all fit variables."""
        _check_type(fitted, (bool,), item_name="fitted")
        if fitted and not self._fitted:
            logger.warning(
                "The property 'fitted' can not be set to 'True' directly. "
                "Please use the .fit() method to fit the clustering algorithm."
            )
        elif fitted and self._fitted:
            logger.warning(
                "The property 'fitted' can not be set to 'True' directly. "
                "The clustering algorithm has already been fitted."
            )
        else:
            self._cluster_centers_ = None
            self._info = None
            self._fitted_data = None
            self._labels_ = None
            self._fitted = False

    @property
    def cluster_centers_(self) -> ScalarFloatArray:
        """Fitted clusters (the microstates maps).

        Returns None if cluster algorithm has not been fitted.

        :type: `~numpy.array` of shape (n_clusters, n_channels) | None
        """
        if self._cluster_centers_ is None:
            assert not self._fitted  # sanity-check
            logger.warning("Clustering algorithm has not been fitted.")
            return None
        return self._cluster_centers_.copy()

    @property
    def fitted_data(self) -> ScalarFloatArray:
        """Data array used to fit the clustering algorithm.

        :type: `~numpy.array` of shape (n_channels, n_samples) | None
        """
        if self._fitted_data is None:
            assert not self._fitted  # sanity-check
            logger.warning("Clustering algorithm has not been fitted.")
            return None
        return self._fitted_data.copy()

    @property
    def labels_(self) -> ScalarIntArray:
        """Microstate label attributed to each sample of the fitted data.

        :type: `~numpy.array` of shape (n_samples, ) | None
        """
        if self._labels_ is None:
            assert not self._fitted  # sanity-check
            logger.warning("Clustering algorithm has not been fitted.")
            return None
        return self._labels_.copy()

    @property
    def cluster_names(self) -> list[str]:
        """Name of the clusters.

        :type: `list`
        """
        return self._cluster_names.copy()

    @cluster_names.setter
    def cluster_names(self, other: Any):
        """Setter for the cluster names."""
        logger.warning(
            "The attribute 'cluster_names' can not be set directly. Please "
            "use the 'rename_clusters' method instead."
        )

    # --------------------------------------------------------------------
    @staticmethod
    def _check_n_clusters(n_clusters: int) -> int:
        """Check that the number of clusters is a positive integer."""
        _check_type(n_clusters, ("int",), item_name="n_clusters")
        if n_clusters <= 0:
            raise ValueError(
                "The number of clusters must be a positive integer. "
                f"Provided: '{n_clusters}'."
            )
        return n_clusters
