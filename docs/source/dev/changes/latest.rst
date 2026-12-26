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

- Copy the :class:`~pycrostates.io.ChInfo` provided to :class:`~pycrostates.io.ChData`, so that instances returned by :func:`~pycrostates.preprocessing.resample` no longer share their channel information (:pr:`316` by `Axel Coiffard-Donaty`_).
