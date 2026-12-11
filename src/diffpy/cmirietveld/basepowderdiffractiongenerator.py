#!/usr/bin/env python
##############################################################################
#
# (c) 2026 diffpy.cmirietveld contributors.
# All rights reserved.
#
# File coded by: Caden Myers, Simon Billinge, Billinge Group members.
#
# See GitHub contributions for a more detailed list of contributors.
# https://github.com/diffpy/diffpy.cmirietveld/graphs/contributors
#
# See LICENSE.rst for license information.
#
##############################################################################
"""Base class of the powder diffraction generators, one per calculation
engine.

BasePowderDiffractionGenerator does everything a generator does that
isn't the calculation itself: the scale, the setters with their checks
and warnings, installing the components again after their settings
change, ``print_info`` and the derivative with respect to the scale. An
engine subclasses it and calculates the unscaled pattern. It translates
each component it supports into its own calculation through a
ComponentTranslation.
"""

__all__ = ["BasePowderDiffractionGenerator", "ComponentTranslation"]

import warnings

import numpy as np

from diffpy.cmirietveld.instruments import Instrument
from diffpy.cmirietveld.peak_profiles import PeakProfile
from diffpy.cmistructure.basestructureparset import BaseStructureParSet
from diffpy.srfit.exceptions import SrFitError
from diffpy.srfit.fitbase import ProfileGenerator


class ComponentTranslation:
    """Translate a component into one engine's calculation.

    An engine holds one translation for each component class it
    supports, in its ``translations``. The generator calls ``install``
    once it has both the component and a structure, and again after a
    setting of the component changes, and calls ``update`` before every
    calculation. A translation keeps no state of its own, so one
    translation serves every generator of its engine.
    """

    def install(self, component, generator):
        """Apply the settings of a component in one generator.

        It must be safe to repeat.

        Parameters
        ----------
        component : Component
            The component, such as a TCHProfile.
        generator : BasePowderDiffractionGenerator
            The generator of the engine the translation belongs to.
        """
        raise NotImplementedError

    def update(self, component, generator):
        """Pass the Parameter values of a component to one generator.

        Parameters
        ----------
        component : Component
            The component, such as a TCHProfile.
        generator : BasePowderDiffractionGenerator
            The generator of the engine the translation belongs to.
        """
        raise NotImplementedError


class BasePowderDiffractionGenerator(ProfileGenerator):
    """Calculate the Bragg intensity of one phase of a powder pattern
    with a calculation engine.

    This is the base class of the generators; each engine is a subclass.
    The generator is assembled from components, one per stage of the
    calculation: an intensity source, an instrument, zero or more
    intensity corrections and a peak profile. The Parameters of each
    component sit under its name, for example
    ``generator.peak_profile.U`` and ``generator.instrument.zero``. The
    generator has no defaults: the structure, the instrument and the peak
    profile are each set before a pattern is calculated, so a script
    always shows which models it refines.

    The generator calculates the Bragg intensity only; a background is
    added in the FitContribution equation.

    An engine implements ``_make_phase``, ``_check_phase``,
    ``_install_phase``, ``_calculate_unscaled_pattern`` and
    ``_get_phase_summary``, and optionally
    ``_compute_unscaled_derivatives``. It lists the components it
    supports in ``translations``.

    Parameters
    ----------
    name : str, optional
        The name of the generator (default "bragg", the name used in
        FitContribution equations such as "bragg + background"). It must
        be a valid attribute name.

    Attributes
    ----------
    phase : ParameterSet or None
        The structure ParameterSet, or None until a structure is set.
    peak_profile : PeakProfile or None
        The peak profile component, or None until one is set.
    instrument : Instrument or None
        The instrument component, or None until one is set.
    translations : dict of type to ComponentTranslation
        The translation of each component class the engine supports. A
        subclass of a listed class uses the translation of its nearest
        listed base class.

    Managed Parameters
    ------------------
    scale
        The scale factor, applied to the calculated pattern.
    """

    translations = {}

    def __init__(self, name="bragg"):
        ProfileGenerator.__init__(self, name)
        self.phase = None
        self._installed_settings = {}
        self._unscaled_pattern = None
        self._unscaled_tth = None
        self._new_parameter("scale", 1.0)
        self.instrument = None
        self.peak_profile = None

    @classmethod
    def register_translation(cls, component_class, translation):
        """Support a component class in this engine.

        The translation is added to this engine's own ``translations``,
        so registering it on an engine doesn't change the engines it
        derives from. Use it to support a component written in another
        package without editing the engine.

        Parameters
        ----------
        component_class : type
            The component class, such as a PeakProfile subclass. Its
            subclasses are supported too, unless they have a translation
            of their own.
        translation : ComponentTranslation
            The translation that installs and updates the component in
            this engine.
        """
        translations = dict(cls.translations)
        translations[component_class] = translation
        cls.translations = translations

    def set_structure(self, structure, name=None):
        """Set the structure used to calculate the pattern.

        The structure is a ParameterSet, or anything the engine makes one
        from, such as a crystal object or the path to a CIF file; the
        engine's class docstring lists them. A ParameterSet is used as it
        is, with its own name.

        Giving the same ParameterSet to several generators shares the
        structure between them.

        Parameters
        ----------
        structure : object
            The structure, the path to a file holding it, or the
            diffpy.cmistructure ParameterSet that adapts it.
        name : str, optional
            The name of the ParameterSet made for a structure that isn't
            one (default "phase"). With a ParameterSet, it must match the
            ParameterSet's own name.

        Raises
        ------
        ValueError
            If the engine can't calculate with ``structure``, or a
            ParameterSet is given with a ``name`` other than its own.

        Warns
        -----
        UserWarning
            If a Parameter of the replaced structure is a variable of a fit
            recipe or constrained in one, since the recipe would refine a
            Parameter that no longer changes the pattern.
        """
        if isinstance(structure, BaseStructureParSet):
            if name is not None and name != structure.name:
                raise ValueError(
                    f"set_structure was given the name '{name}' with a "
                    "ParameterSet, which keeps its own name, "
                    f"'{structure.name}'. Please leave out the name, or give "
                    "it when you create the ParameterSet."
                )
            phase = structure
        else:
            phase = self._make_phase(structure, name or "phase")
        self._check_phase(phase, "set_structure")
        self._replace_phase(phase, "set_structure")

    def set_structure_from_parset(self, phase):
        """Set the structure from an existing ParameterSet.

        This is the same as ``set_structure`` with a ParameterSet. It is
        kept so the generator has the same methods as
        diffpy.cmipdf's PDF generators.

        Parameters
        ----------
        phase : ParameterSet
            The diffpy.cmistructure ParameterSet that adapts a structure.

        Raises
        ------
        ValueError
            If the engine can't calculate with ``phase``.

        Warns
        -----
        UserWarning
            If a Parameter of the replaced structure is a variable of a fit
            recipe or constrained in one.
        """
        self._check_phase(phase, "set_structure_from_parset")
        self._replace_phase(phase, "set_structure_from_parset")

    def set_peak_profile(self, peak_profile):
        """Set the peak profile component.

        The peak profile replaces the one set before, with its Parameters
        under ``peak_profile``. It is installed once the generator has a
        structure, so it can be set before or after the structure.

        Parameters
        ----------
        peak_profile : PeakProfile
            The peak profile. It can be shared with other generators.

        Raises
        ------
        ValueError
            If ``peak_profile`` is not a PeakProfile, or is one the engine
            doesn't support.

        Warns
        -----
        UserWarning
            If a Parameter of the replaced peak profile is a variable of a
            fit recipe or constrained in one, since the recipe would refine
            a Parameter that no longer changes the pattern.
        """
        self._set_component(
            "peak_profile",
            peak_profile,
            PeakProfile,
            "PseudoVoigtProfile or TCHProfile",
        )

    def set_instrument(self, instrument):
        """Set the instrument component.

        The instrument replaces the one set before, with its Parameters
        under ``instrument``. It is installed once the generator has a
        structure, so it can be set before or after the structure.

        Parameters
        ----------
        instrument : Instrument
            The instrument. All the generators of one dataset share it.

        Raises
        ------
        ValueError
            If ``instrument`` is not an Instrument, or is one the engine
            doesn't support.

        Warns
        -----
        UserWarning
            If a Parameter of the replaced instrument is a variable of a
            fit recipe or constrained in one, since the recipe would refine
            a Parameter that no longer changes the pattern.
        """
        self._set_component(
            "instrument",
            instrument,
            Instrument,
            "ConstantWavelengthInstrument",
        )

    def add_intensity_correction(self, correction):
        """Add an intensity correction component.

        Parameters
        ----------
        correction : IntensityCorrection
            The correction. Its Parameters sit under its name.

        Raises
        ------
        ValueError
            If ``correction`` is not an IntensityCorrection.
        """
        raise NotImplementedError

    def set_intensity_source(self, intensity_source):
        """Set the intensity source component.

        Parameters
        ----------
        intensity_source : IntensitySource
            The intensity source, which replaces the structure.

        Raises
        ------
        ValueError
            If ``intensity_source`` is not an IntensitySource.
        """
        raise NotImplementedError

    def print_info(self):
        """Print what the generator holds.

        The engine's class name and the generator's name are printed
        first, then the scale, the structure, the instrument and the
        peak profile, each under the name its Parameters sit under, so a
        user can check a setup before refining it. The structure shows
        the engine's summary of it and the values the engine lists, such
        as the lattice parameters. Each component shows its type, then
        its settings from ``get_settings`` on one line if it has any,
        then the current value of each of its Parameters. Anything that
        isn't set yet shows "not set".
        """
        lines = [
            f"{type(self).__name__} '{self.name}'",
            f"  scale = {_format_value(self.scale.value)}",
        ]
        if self.phase is None:
            lines.append("  phase: not set")
        else:
            summary, phase_values = self._get_phase_summary()
            lines.append(f"  {self.phase.name}: {summary}")
            for value_name, value in phase_values.items():
                lines.append(f"    {value_name} = {_format_value(value)}")
        components = {
            "instrument": self.instrument,
            "peak_profile": self.peak_profile,
        }
        for component_name, component in components.items():
            if component is None:
                lines.append(f"  {component_name}: not set")
                continue
            lines.append(f"  {component_name}: {type(component).__name__}")
            settings = []
            for setting_name, value in component.get_settings().items():
                settings.append(f"{setting_name} = {_format_value(value)}")
            if settings:
                lines.append(f"    settings: {', '.join(settings)}")
            for parameter in component.iterate_over_parameters():
                lines.append(
                    f"    {parameter.name} = {_format_value(parameter.value)}"
                )
        print("\n".join(lines))

    def __call__(self, tth):
        """Calculate the Bragg intensity.

        Each component whose settings changed since it was last installed
        is installed again through its translation. Then each component's
        Parameter values are passed to the engine, and the engine's
        unscaled pattern is multiplied by ``scale``.

        Parameters
        ----------
        tth : ndarray
            The 2theta values in degrees at which to calculate the
            pattern.

        Returns
        -------
        ndarray
            The calculated Bragg intensity at each 2theta value.

        Raises
        ------
        SrFitError
            If no structure, instrument or peak profile is set, or a
            component isn't ready, such as an instrument without a
            wavelength.
        ValueError
            If the engine can't calculate with a component's Parameter
            value.
        """
        self._check_setup()
        components = [self.instrument, self.peak_profile]
        for component in components:
            component._validate()
        for component in components:
            installed_component, installed_version = (
                self._installed_settings.get(component.name, (None, None))
            )
            if (
                installed_component is not component
                or installed_version != component.settings_version
            ):
                self._get_translation(component).install(component, self)
                self._installed_settings[component.name] = (
                    component,
                    component.settings_version,
                )
        for component in components:
            self._get_translation(component).update(component, self)
        tth = np.asarray(tth, dtype=float)
        self._unscaled_pattern = self._calculate_unscaled_pattern(tth)
        self._unscaled_tth = tth.copy()
        bragg_intensity = self.scale.value * self._unscaled_pattern
        return bragg_intensity

    def compute_derivatives(self, x, parameters):
        """Compute the pattern's derivatives with respect to Parameters.

        The derivative with respect to ``scale`` is the unscaled pattern,
        so it costs no calculation and holds at a scale of 0 too. The
        engine gives the unscaled pattern's derivatives for the other
        Parameters it can differentiate, and they are multiplied by the
        scale. Every Parameter left out is differentiated by finite
        differences in ``FitRecipe.compute_jacobian``.

        Parameters
        ----------
        x : numpy.ndarray
            The 2theta values in degrees the pattern is calculated at.
        parameters : list of Parameter
            The generator's Parameters that free variables of the fit
            reach.

        Returns
        -------
        dict
            The derivative of the pattern at ``x`` for ``scale``, when it
            is in ``parameters``, and for each Parameter the engine can
            differentiate, keyed by Parameter.
        """
        x = np.asarray(x, dtype=float)
        if self.profile is not None and np.array_equal(x, self.profile.x):
            # Recalculates only if a Parameter changed since the last call
            self.get_value()
        if self._unscaled_tth is None or not np.array_equal(
            x, self._unscaled_tth
        ):
            self(x)
        engine_parameters = []
        for parameter in parameters:
            if parameter is not self.scale:
                engine_parameters.append(parameter)
        engine_derivatives = self._compute_unscaled_derivatives(
            x, engine_parameters
        )
        derivatives = {}
        for parameter in parameters:
            if parameter is self.scale:
                derivatives[parameter] = self._unscaled_pattern.copy()
        for parameter, derivative in engine_derivatives.items():
            derivatives[parameter] = self.scale.value * derivative
        return derivatives

    def _make_phase(self, structure, name):
        # Return a new ParameterSet named name for a structure that isn't
        # a ParameterSet, or raise a two-part ValueError
        raise NotImplementedError

    def _check_phase(self, phase, setter_name):
        # Raise a two-part ValueError naming setter_name if the engine
        # can't calculate with the ParameterSet
        raise NotImplementedError

    def _install_phase(self, phase):
        # Set the engine up for a new structure
        raise NotImplementedError

    def _calculate_unscaled_pattern(self, tth):
        # Return the Bragg intensity at tth before the scale is applied,
        # after every component is installed and updated
        raise NotImplementedError

    def _compute_unscaled_derivatives(self, tth, parameters):
        # Return {Parameter: derivative} of the unscaled pattern for the
        # Parameters the engine can differentiate; scale is never given
        derivatives = {}
        return derivatives

    def _get_phase_summary(self):
        # Return a one-line description of the structure, and a dict of
        # the values print_info shows under it
        raise NotImplementedError

    def _validate(self):
        self._check_setup()
        ProfileGenerator._validate(self)

    def _check_setup(self):
        if self.phase is None:
            raise SrFitError(
                "The generator has no structure. Please set one with "
                "set_structure or set_structure_from_parset."
            )
        if self.instrument is None:
            raise SrFitError(
                "The generator has no instrument. Please set one with "
                "set_instrument, such as a ConstantWavelengthInstrument."
            )
        if self.peak_profile is None:
            raise SrFitError(
                "The generator has no peak profile. Please set one with "
                "set_peak_profile, such as a PseudoVoigtProfile or a "
                "TCHProfile."
            )

    def _get_translation(self, component):
        translation = None
        for component_class in type(component).__mro__:
            if component_class in self.translations:
                translation = self.translations[component_class]
                break
        return translation

    def _replace_phase(self, phase, setter_name):
        if self.phase is not None:
            _warn_if_parameters_used(self.phase, setter_name, "structure")
            self.remove_parameter_set(self.phase)
        self.phase = phase
        self.add_parameter_set(phase)
        self._install_phase(phase)
        self._installed_settings = {}
        self._flush(other=(self,))

    def _set_component(self, component_name, component, base_class, examples):
        setter_name = f"set_{component_name}"
        kind = component_name.replace("_", " ")
        given_name = type(component).__name__
        if not isinstance(component, base_class):
            raise ValueError(
                f"{setter_name} was given {_get_article(given_name)} "
                f"{given_name}, which is not {_get_article(kind)} {kind}. "
                f"Please give {_get_article(base_class.__name__)} "
                f"{base_class.__name__}, such as {examples}."
            )
        if self._get_translation(component) is None:
            supported_names = []
            for component_class in self.translations:
                if issubclass(component_class, base_class):
                    supported_names.append(component_class.__name__)
            raise ValueError(
                f"{setter_name} was given {_get_article(given_name)} "
                f"{given_name}, which {type(self).__name__} can't calculate "
                f"with. Please give {_get_article(kind)} {kind} it supports: "
                f"{', '.join(supported_names)}."
            )
        old_component = getattr(self, component_name)
        if old_component is not None:
            _warn_if_parameters_used(old_component, setter_name, kind)
            self.remove_parameter_set(old_component)
        setattr(self, component_name, component)
        self.add_parameter_set(component)
        self._flush(other=(self,))


def _warn_if_parameters_used(parameter_set, setter_name, kind):
    # A Parameter is observed by its ParameterSet alone, unless a recipe
    # variable proxies it, which adds the recipe's observer
    used_names = []
    for parameter in parameter_set.iterate_over_parameters():
        if len(parameter._observers) > 1 or parameter.constrained:
            if parameter.name not in used_names:
                used_names.append(parameter.name)
    if not used_names:
        return
    warnings.warn(
        f"{setter_name} replaced {_get_article(kind)} {kind} whose "
        f"Parameters are used in a fit recipe: {', '.join(used_names)}. "
        "The recipe would still refine them, but they no longer change the "
        f"pattern. Please call {setter_name} before adding the {kind}'s "
        "Parameters to the recipe.",
        UserWarning,
        stacklevel=4,
    )


def _format_value(value):
    if value is None:
        formatted_value = "not set"
    elif isinstance(value, str):
        formatted_value = value
    else:
        formatted_value = f"{value:g}"
    return formatted_value


def _get_article(word):
    article = "an" if word[0].lower() in "aeiou" else "a"
    return article


# End of file
