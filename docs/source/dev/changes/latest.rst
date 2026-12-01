.. NOTE: we use cross-references to highlight new functions and classes.
   Please follow the examples below, so the changelog page will have a link to
   the function/class documentation.

.. NOTE: there are 3 separate sections for changes, based on type:
   - "Enhancements" for new features
   - "Bugs" for bug fixes
   - "API changes" for backward-incompatible changes

.. include:: ./names.inc

.. _latest:

Version 0.7
-----------

Enhancements
~~~~~~~~~~~~

- Update ``pycrostates`` function to use different GFP computation functions based on data type (:pr:`197` by `Victor Férat`_).
- Update the distance function used in ``pycrostates.metrics`` from ``1 / |corrcoef|`` to ``1 - |corrcoef|`` (:pr:`220` by `Victor Férat`_).
- Add optional correlation-threshold rejection to cluster prediction and apply smoothing independently between unlabeled samples. (:pr:`291` by `Victor Férat`_).

Bugs
~~~~
- Fix :meth:`~pycrostates.cluster.ModKMeans.reorder_clusters` assigning wrong labels when the new order is not a simple swap of clusters, e.g. when reordering with a ``template`` (:pr:`306` by `Chen-Yang Su`_).
- Fix label smoothing hanging indefinitely when the iterations oscillate between two segmentations, and cap the number of iterations (:pr:`274` by `Victor Férat`_).
- Update compensation_grade value in tests for mne.version >= 1.13 (:pr:`296` by `Victor Férat`_).
- Update montage name from ``standard_1020`` to ``colin27_1005`` for mne.version >= 1.13 (:pr:`276` by `Victor Férat`_).
- Fix bug in ``_channel_spatial_filter`` function that caused an error when the several neighbours had the same value (:pr:`235` by `Victor Férat`_, `Armen Bagdasarov`_ and `Rohan Kandasamy`_).

API and behavior changes
~~~~~~~~~~~~~~~~~~~~~~~~

- Fix the data and map normalization used for label smoothing to match the original Pascual-Marqui implementation. The effect of a given ``factor`` value on the segmentation changes (:pr:`274` by `Frederic von Wegner`_ and `Victor Férat`_).
- Add optional correlation-threshold rejection to cluster prediction and apply smoothing independently between unlabeled samples. (:pr:`291` by `Victor Férat`_).
