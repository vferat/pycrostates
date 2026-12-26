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

- Fix memory usage of :func:`~pycrostates.segmentation.excess_entropy_rate` and :func:`~pycrostates.segmentation.partial_auto_information_function` for long histories, and fix :func:`~pycrostates.segmentation.excess_entropy_rate` with ``history_length=2`` (:pr:`311` by `Axel Coiffard-Donaty`_).
