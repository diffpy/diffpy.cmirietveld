**Added:**

* Add ``BasePowderDiffractionGenerator``, the base class of the powder diffraction generators, so a new calculation engine subclasses it and calculates only the unscaled pattern.
* Add ``ComponentTranslation`` and ``register_translation``, so an engine can support a component, including one from another package, without editing the engine.
* Add ``PowderDiffractionGenerator.compute_derivatives``, which gives the pattern's derivative with respect to ``scale`` without calculating the pattern again.

**Changed:**

* <news item>

**Deprecated:**

* <news item>

**Removed:**

* <news item>

**Fixed:**

* <news item>

**Security:**

* <news item>
