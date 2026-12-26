.. NOTE: we use cross-references to highlight new functions and classes.
   Please follow the examples below, so the changelog page will have a link to
   the function/class documentation.

.. NOTE: there are 3 separate sections for changes, based on type:
   - "Enhancements" for new features
   - "Bugs" for bug fixes
   - "API changes" for backward-incompatible changes

.. include:: ./names.inc

.. _latest:

Version 0.8
-----------

Bugs
~~~~

- Fix plots of :class:`~pycrostates.segmentation.RawSegmentation` which raised an error for some values of ``tmin`` and ``tmax``, and support all matplotlib colormaps in the segmentation plots (:pr:`317` by `Axel Coiffard-Donaty`_).
