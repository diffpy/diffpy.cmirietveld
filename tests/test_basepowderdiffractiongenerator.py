import re

import numpy as np
import pytest
from conftest import (
    PBSO4_CIF,
    ExternalEngine,
    ExternalWidthTranslation,
)
from pyobjcryst.crystal import create_crystal_from_cif

from diffpy.cmirietveld.instruments import ConstantWavelengthInstrument
from diffpy.cmirietveld.peak_profiles import PseudoVoigtProfile, TCHProfile
from diffpy.srfit.fitbase import FitContribution, FitRecipe, Profile

PBSO4_TTH = np.arange(16.0, 110.0, 0.025)


class ExternalTCHProfile(TCHProfile):
    """A TCH profile a user subclasses to add a method of their own."""

    def get_gaussian_widths(self):
        gaussian_widths = (self.U.value, self.V.value, self.W.value)
        return gaussian_widths


def test_init(engine_class):
    # Test a new generator of each engine before anything is set
    # Expected: It is named bragg, has no structure, no instrument and no
    # peak profile, since a user chooses each of them, and its scale is 1.
    generator = engine_class()
    actual_name = generator.name
    actual_phase = generator.phase
    actual_instrument = generator.instrument
    actual_peak_profile = generator.peak_profile
    actual_scale = generator.scale.value
    expected_name = "bragg"
    expected_phase = None
    expected_instrument = None
    expected_peak_profile = None
    expected_scale = 1.0
    assert actual_name == expected_name
    assert actual_phase == expected_phase
    assert actual_instrument == expected_instrument
    assert actual_peak_profile == expected_peak_profile
    assert actual_scale == expected_scale


def test_call_after_scale_change(pbso4_engine_generator):
    # Test that each engine's pattern is multiplied by the scale
    # Expected: After a user sets the scale to 2.5, the pattern is 2.5
    # times the pattern at a scale of 1.
    # Calculate the pattern at a scale of 1, then at 2.5
    unscaled_pattern = pbso4_engine_generator(PBSO4_TTH)
    pbso4_engine_generator.scale.set_value(2.5)
    actual_pattern = pbso4_engine_generator(PBSO4_TTH)
    expected_pattern = 2.5 * unscaled_pattern
    assert np.max(unscaled_pattern) > 0
    assert np.allclose(actual_pattern, expected_pattern)


def test_call_after_instrument_setting_change(pbso4_engine_generator):
    # Test that each engine installs a component again after one of its
    # settings changes
    # Expected: After a user changes the polarization rate, the pattern
    # changes, and after they change it back, the pattern is the first
    # one again.
    # Calculate the pattern, then change the polarization rate and back
    instrument = pbso4_engine_generator.instrument
    first_pattern = pbso4_engine_generator(PBSO4_TTH)
    instrument.set_polarization(0.5)
    polarized_pattern = pbso4_engine_generator(PBSO4_TTH)
    instrument.set_polarization(0.0)
    actual_pattern = pbso4_engine_generator(PBSO4_TTH)
    expected_pattern = first_pattern
    assert not np.allclose(polarized_pattern, first_pattern)
    assert np.allclose(actual_pattern, expected_pattern)


@pytest.mark.parametrize(
    "setter_name, component_name, parameter_name, new_component_class, "
    "expected_msg",
    [
        # Test that each engine's setters warn when the component they
        # replace has Parameters in a fit recipe
        # C1: A user adds the peak profile's W to their recipe, then sets
        # a new TCH profile.
        # Expected: A UserWarning names W and says to set the profile before
        # adding its Parameters to the recipe.
        pytest.param(
            "set_peak_profile",
            "peak_profile",
            "W",
            TCHProfile,
            "set_peak_profile replaced a peak profile whose Parameters are "
            "used in a fit recipe: W. The recipe would still refine them, "
            "but they no longer change the pattern. Please call "
            "set_peak_profile before adding the peak profile's Parameters "
            "to the recipe.",
            id="peak-profile",
        ),
        # C2: A user adds the instrument's zero to their recipe, then gives
        # the generator an instrument they set up.
        # Expected: A UserWarning names zero and says to set the instrument
        # before adding its Parameters to the recipe.
        pytest.param(
            "set_instrument",
            "instrument",
            "zero",
            ConstantWavelengthInstrument,
            "set_instrument replaced an instrument whose Parameters are used "
            "in a fit recipe: zero. The recipe would still refine them, but "
            "they no longer change the pattern. Please call set_instrument "
            "before adding the instrument's Parameters to the recipe.",
            id="instrument",
        ),
    ],
)
def test_setter_warns_recipe_variable_replaced(
    pbso4_engine_generator,
    setter_name,
    component_name,
    parameter_name,
    new_component_class,
    expected_msg,
):
    # Add one of the current component's Parameters to a recipe
    recipe = FitRecipe()
    component = getattr(pbso4_engine_generator, component_name)
    recipe.add_variable(component.get(parameter_name))
    # Replace the component
    with pytest.warns(UserWarning, match=re.escape(expected_msg)):
        getattr(pbso4_engine_generator, setter_name)(new_component_class())


def test_print_info_before_setup(engine_class, capsys):
    # Test printing what a new generator of each engine holds
    # Expected: The engine's class name and the generator's name, then the
    # scale, and "not set" for the structure, the instrument and the peak
    # profile.
    generator = engine_class()
    generator.print_info()
    actual_info = capsys.readouterr().out
    expected_info = (
        f"{engine_class.__name__} 'bragg'\n"
        "  scale = 1\n"
        "  phase: not set\n"
        "  instrument: not set\n"
        "  peak_profile: not set\n"
    )
    assert actual_info == expected_info


@pytest.mark.parametrize(
    "scale",
    [
        # Test the derivative of each engine's pattern with respect to the
        # scale
        # C1: A user's scale is 2.
        # Expected: The derivative is the pattern at a scale of 1.
        pytest.param(2.0, id="scale-2"),
        # C2: A user starts a fit with the scale at 0.
        # Expected: The derivative is still the pattern at a scale of 1,
        # not a division by zero.
        pytest.param(0.0, id="scale-0"),
    ],
)
def test_compute_derivatives_for_scale(pbso4_engine_generator, scale):
    # Calculate the pattern at a scale of 1, then set the user's scale
    unscaled_pattern = pbso4_engine_generator(PBSO4_TTH)
    pbso4_engine_generator.scale.set_value(scale)
    derivatives = pbso4_engine_generator.compute_derivatives(
        PBSO4_TTH, [pbso4_engine_generator.scale]
    )
    actual_derivative = derivatives[pbso4_engine_generator.scale]
    expected_derivative = unscaled_pattern
    assert np.allclose(actual_derivative, expected_derivative)


def test_compute_derivatives_for_scale_in_contribution(pbso4_engine_generator):
    # Test the scale derivative of a generator in a FitContribution, where
    # a fit calculates the pattern on the profile's points
    # Expected: The derivative is the pattern at a scale of 1, after a
    # user changes the scale and the peak width without calculating the
    # pattern again.
    # Put the generator in a contribution and calculate the pattern
    profile = Profile()
    profile.set_observed_profile(PBSO4_TTH, np.zeros_like(PBSO4_TTH))
    contribution = FitContribution("xray")
    contribution.set_profile(profile)
    contribution.add_profile_generator(pbso4_engine_generator)
    contribution.set_equation("bragg")
    contribution.evaluate()
    # Change the scale and the peak width
    pbso4_engine_generator.scale.set_value(3.0)
    pbso4_engine_generator.peak_profile.W.set_value(0.02)
    derivatives = pbso4_engine_generator.compute_derivatives(
        PBSO4_TTH, [pbso4_engine_generator.scale]
    )
    actual_derivative = derivatives[pbso4_engine_generator.scale]
    expected_derivative = pbso4_engine_generator(PBSO4_TTH) / 3.0
    assert np.allclose(actual_derivative, expected_derivative)


def test_compute_derivatives_with_engine_derivative():
    # Test that an engine's own derivative is multiplied by the scale
    # Expected: For a user refining W at a scale of 3, the derivative with
    # respect to W matches the central difference of the pattern.
    # Set up an ExternalEngine generator at a scale of 3
    generator = ExternalEngine()
    generator.set_structure(create_crystal_from_cif(str(PBSO4_CIF)))
    instrument = ConstantWavelengthInstrument()
    instrument.set_wavelength(1.5406)
    generator.set_instrument(instrument)
    tch_profile = TCHProfile()
    tch_profile.W.set_value(0.01)
    generator.set_peak_profile(tch_profile)
    generator.scale.set_value(3.0)
    # Differentiate the pattern analytically, then by central differences
    derivatives = generator.compute_derivatives(PBSO4_TTH, [tch_profile.W])
    actual_derivative = derivatives[tch_profile.W]
    tch_profile.W.set_value(0.01 + 1e-7)
    pattern_above = generator(PBSO4_TTH)
    tch_profile.W.set_value(0.01 - 1e-7)
    pattern_below = generator(PBSO4_TTH)
    expected_derivative = (pattern_above - pattern_below) / 2e-7
    assert np.allclose(actual_derivative, expected_derivative, atol=1e-3)


def test_set_peak_profile_with_unsupported_profile():
    # Test giving an engine a peak profile it doesn't support
    # Expected: A ValueError names the profile and the engine, and lists
    # the peak profiles the engine supports.
    generator = ExternalEngine()
    expected_msg = (
        "set_peak_profile was given a PseudoVoigtProfile, which "
        "ExternalEngine can't calculate with. Please give a peak profile it "
        "supports: TCHProfile."
    )
    with pytest.raises(ValueError, match=re.escape(expected_msg)):
        generator.set_peak_profile(PseudoVoigtProfile())


def test_call_with_subclass_of_supported_profile(pbso4_engine_generator):
    # Test giving an engine a subclass of a peak profile it supports, as a
    # user does to add a method of their own
    # Expected: The pattern equals the one with the TCH profile it derives
    # from, since the subclass uses the TCH profile's translation.
    # Calculate with a TCH profile, then with the subclass
    expected_pattern = pbso4_engine_generator(PBSO4_TTH)
    external_tch_profile = ExternalTCHProfile()
    external_tch_profile.W.set_value(0.01)
    pbso4_engine_generator.set_peak_profile(external_tch_profile)
    actual_pattern = pbso4_engine_generator(PBSO4_TTH)
    assert np.allclose(actual_pattern, expected_pattern)


def test_register_translation():
    # Test supporting a peak profile in an engine without editing the
    # engine, as a contributor does for a profile from another package
    # Expected: After the contributor registers a translation for the
    # pseudo-Voigt profile on their engine, a generator of it calculates
    # with the profile, here with the same pattern as a TCH profile of the
    # same Gaussian widths.
    # Register the translation on a subclass of the external engine
    class ContributedEngine(ExternalEngine):
        pass

    ContributedEngine.register_translation(
        PseudoVoigtProfile, ExternalWidthTranslation()
    )
    # Calculate with a TCH profile, then with a pseudo-Voigt profile
    generator = ContributedEngine()
    generator.set_structure(create_crystal_from_cif(str(PBSO4_CIF)))
    instrument = ConstantWavelengthInstrument()
    instrument.set_wavelength(1.5406)
    generator.set_instrument(instrument)
    tch_profile = TCHProfile()
    tch_profile.W.set_value(0.01)
    generator.set_peak_profile(tch_profile)
    expected_pattern = generator(PBSO4_TTH)
    pseudo_voigt_profile = PseudoVoigtProfile()
    pseudo_voigt_profile.W.set_value(0.01)
    generator.set_peak_profile(pseudo_voigt_profile)
    actual_pattern = generator(PBSO4_TTH)
    assert np.allclose(actual_pattern, expected_pattern)


def test_register_translation_leaves_parent_engine_unchanged():
    # Test that registering a translation on a contributed engine doesn't
    # change the engine it derives from
    # Expected: The external engine still rejects the pseudo-Voigt profile
    # registered on the contributed engine.
    # Register the translation on a subclass of the external engine
    class ContributedEngine(ExternalEngine):
        pass

    ContributedEngine.register_translation(
        PseudoVoigtProfile, ExternalWidthTranslation()
    )
    # Give the external engine the pseudo-Voigt profile
    generator = ExternalEngine()
    expected_msg = (
        "set_peak_profile was given a PseudoVoigtProfile, which "
        "ExternalEngine can't calculate with. Please give a peak profile it "
        "supports: TCHProfile."
    )
    with pytest.raises(ValueError, match=re.escape(expected_msg)):
        generator.set_peak_profile(PseudoVoigtProfile())
