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

- Raise an error when several clusters share the same name, instead of silently dropping parameters in :meth:`~pycrostates.segmentation.RawSegmentation.compute_parameters` (:pr:`313` by `Axel Coiffard-Donaty`_).

API and behavior changes
~~~~~~~~~~~~~~~~~~~~~~~~

- Deprecate the argument ``norm_gfp`` of :meth:`~pycrostates.segmentation.RawSegmentation.compute_parameters`, which has no effect (:pr:`313` by `Axel Coiffard-Donaty`_).
