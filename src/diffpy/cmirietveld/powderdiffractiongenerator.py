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
"""Powder diffraction profile generator of the ObjCryst engine.

The PowderDiffractionGenerator class calculates the Bragg intensity of
one phase of a powder diffraction pattern with pyobjcryst. It mirrors
srfit's PDFGenerator, so a structure ParameterSet can be shared between
PowderDiffractionGenerators for several datasets and a PDFGenerator.
"""

__all__ = ["PowderDiffractionGenerator"]

from pathlib import Path

import numpy as np
from pyobjcryst import ObjCrystException
from pyobjcryst.crystal import Crystal, create_crystal_from_cif
from pyobjcryst.powderpattern import PowderPattern

from diffpy.cmirietveld.basepowderdiffractiongenerator import (
    BasePowderDiffractionGenerator,
    ComponentTranslation,
)
from diffpy.cmirietveld.instruments import Instrument
from diffpy.cmirietveld.peak_profiles import PeakProfile
from diffpy.cmistructure import structure_to_parameter_set
from diffpy.cmistructure.basestructureparset import BaseStructureParSet

PLACEHOLDER_TTH = np.linspace(5.0, 175.0, 1000)
# ObjCryst draws each reflection out to 5 times its full width at 4% of
# its maximum on either side of its center
PROFILE_CUTOFF_INTENSITY = 0.04
PROFILE_EXTENT_FACTOR = 5.0
GRID_HEADROOM = 2.0
MAX_TTH = 180.0


class _ComponentMethodsTranslation(ComponentTranslation):
    # Calls the component's own install and update with the generator's
    # pyobjcryst pattern and diffraction component

    def install(self, component, generator):
        component.install(generator._pattern, generator._diffraction)

    def update(self, component, generator):
        component.update(generator._pattern, generator._diffraction)


class PowderDiffractionGenerator(BasePowderDiffractionGenerator):
    """Calculate the Bragg intensity of one phase of a powder pattern
    with pyobjcryst.

    This is the ObjCryst engine. The generator is assembled from
    components, one per stage of the calculation: an intensity source,
    an instrument, zero or more intensity corrections and a peak
    profile. The Parameters of each component sit under its name, for
    example ``generator.peak_profile.U`` and ``generator.instrument.zero``.
    The generator has no defaults: the structure, the instrument and the
    peak profile are each set before a pattern is calculated, so a script
    always shows which models it refines.

    The structure is a pyobjcryst Crystal, the path to a CIF file, or a
    diffpy.cmistructure ParameterSet that adapts a Crystal. A Crystal or
    a path is adapted to a new ParameterSet, and a path is first read
    into a new Crystal. Giving several generators the same path doesn't
    share the structure: each reads the file again.

    The generator calculates the Bragg intensity only; a background is
    added in the FitContribution equation. Only the derivative with
    respect to ``scale`` is analytic; a fit differentiates the other
    Parameters by finite differences.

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

    Managed Parameters
    ------------------
    scale
        The scale factor, applied to the calculated pattern.
    """

    translations = {
        PeakProfile: _ComponentMethodsTranslation(),
        Instrument: _ComponentMethodsTranslation(),
    }

    def __init__(self, name="bragg"):
        BasePowderDiffractionGenerator.__init__(self, name)
        self._pattern = None
        self._diffraction = None
        self._last_tth = np.empty(0)
        self._grid_top = -np.inf
        self._width_ratio = 1.0
        self._width_ratio_key = None

    def _make_phase(self, structure, name):
        if isinstance(structure, (str, Path)):
            crystal = _read_crystal_from_cif(Path(structure))
        else:
            crystal = structure
        if not isinstance(crystal, Crystal):
            raise ValueError(
                f"set_structure was given a {type(structure).__name__}, "
                "which the powder diffraction generator can't calculate "
                "with. Please give a pyobjcryst Crystal, the path to a CIF "
                "file, or a ParameterSet made from a Crystal."
            )
        phase = structure_to_parameter_set(name, crystal)
        return phase

    def _check_phase(self, phase, setter_name):
        if isinstance(phase, BaseStructureParSet) and isinstance(
            phase.structure, Crystal
        ):
            return
        if setter_name == "set_structure":
            accepted = (
                "a pyobjcryst Crystal, the path to a CIF file, or a "
                "ParameterSet made from a Crystal"
            )
        else:
            accepted = "a ParameterSet made from a pyobjcryst Crystal"
        raise ValueError(
            f"{setter_name} was given a {type(phase).__name__}, which the "
            "powder diffraction generator can't calculate with. Please give "
            f"{accepted}."
        )

    def _install_phase(self, phase):
        self._pattern = PowderPattern()
        self._set_tth(PLACEHOLDER_TTH)
        self._diffraction = self._pattern.AddPowderPatternDiffraction(
            phase.structure
        )

    def _calculate_unscaled_pattern(self, tth):
        # ObjCryst only lists the reflections up to the top of its grid,
        # so a reflection just above tth would leave out its tail inside
        # it. The pattern is calculated on tth extended upwards at its
        # last step, as far as a reflection can reach back into tth with
        # the current peak width and zero shift, and only the points of
        # tth are returned. A peak width that depends on hkl is measured
        # on all the reflections listed, again whenever a Parameter of
        # the peak profile changes.
        self._update_grid(tth)
        self._pattern.Prepare()
        used_width_ratio = self._width_ratio
        self._width_ratio = self._get_width_ratio()
        if self._width_ratio > used_width_ratio and self._update_grid(tth):
            self._pattern.Prepare()
        grid_pattern = np.array(self._pattern.GetPowderPatternCalc())
        unscaled_pattern = grid_pattern[: len(tth)]
        return unscaled_pattern

    def _get_phase_summary(self):
        crystal = self.phase.structure
        summary = (
            f"Crystal '{crystal.GetName()}', "
            f"space group {crystal.GetSpaceGroup().GetName()}"
        )
        phase_values = {}
        for length_name in ["a", "b", "c"]:
            phase_values[length_name] = self.phase.get(length_name).value
        for angle_name in ["alpha", "beta", "gamma"]:
            angle = self.phase.get(angle_name).value
            phase_values[angle_name] = np.degrees(angle)
        return summary, phase_values

    def _update_grid(self, tth):
        # ObjCryst leaves out the reflections above the top of its grid
        needed_grid_top = self._get_needed_grid_top(tth)
        grid_changed = (
            not np.array_equal(tth, self._last_tth)
            or needed_grid_top > self._grid_top
        )
        if grid_changed:
            self._set_tth(tth, needed_grid_top)
        return grid_changed

    def _get_width_ratio(self):
        # The largest ratio of a reflection's width to the width without
        # hkl, which depends mostly on the direction of hkl, not its angle
        profile_values = []
        for parameter in self.peak_profile.iterate_over_parameters():
            profile_values.append(parameter.value)
        width_ratio_key = (
            self.peak_profile,
            self.peak_profile.settings_version,
            tuple(profile_values),
            self._diffraction.GetNbRefl(),
        )
        if width_ratio_key == self._width_ratio_key:
            return self._width_ratio
        reflection_tth = 2 * np.array(self._diffraction.GetTheta())
        miller_h = np.array(self._diffraction.GetH())
        miller_k = np.array(self._diffraction.GetK())
        miller_l = np.array(self._diffraction.GetL())
        profile = self._diffraction.GetProfile()
        width_ratio = 1.0
        for index in range(len(reflection_tth)):
            center = self._pattern.X2XCorr(reflection_tth[index])
            isotropic_width = profile.GetFullProfileWidth(
                PROFILE_CUTOFF_INTENSITY, center, 0, 0, 0
            )
            reflection_width = profile.GetFullProfileWidth(
                PROFILE_CUTOFF_INTENSITY,
                center,
                miller_h[index],
                miller_k[index],
                miller_l[index],
            )
            width_ratio = max(width_ratio, reflection_width / isotropic_width)
        self._width_ratio_key = width_ratio_key
        return width_ratio

    def _get_needed_grid_top(self, tth):
        if len(tth) < 2:
            return tth[-1] if len(tth) else -np.inf
        tth_max = tth[-1]
        step = tth[-1] - tth[-2]
        profile = self._diffraction.GetProfile()
        reach_center = tth_max
        for _ in range(20):
            isotropic_width = profile.GetFullProfileWidth(
                PROFILE_CUTOFF_INTENSITY, np.radians(reach_center), 0, 0, 0
            )
            width = self._width_ratio * np.degrees(isotropic_width)
            new_reach_center = min(
                tth_max + 2 * step + PROFILE_EXTENT_FACTOR * width, MAX_TTH
            )
            if abs(new_reach_center - reach_center) < 0.1 * step:
                break
            reach_center = max(reach_center, new_reach_center)
        corrected_center = np.degrees(
            self._pattern.X2XCorr(np.radians(reach_center))
        )
        needed_grid_top = 2 * reach_center - corrected_center
        return needed_grid_top

    def _set_tth(self, tth, needed_grid_top=None):
        self._last_tth = np.array(tth, dtype=float)
        grid_tth = self._last_tth
        if needed_grid_top is not None and len(tth) >= 2:
            step = tth[-1] - tth[-2]
            margin = GRID_HEADROOM * (needed_grid_top - tth[-1])
            n_extra_points = max(int(np.ceil(margin / step)), 0)
            extra_tth = tth[-1] + step * np.arange(1, n_extra_points + 1)
            extra_tth = extra_tth[extra_tth < MAX_TTH]
            grid_tth = np.concatenate((self._last_tth, extra_tth))
        self._grid_top = grid_tth[-1] if len(grid_tth) else -np.inf
        self._pattern.SetPowderPatternX(np.radians(grid_tth))
        self._pattern.SetPowderPatternObs(np.zeros_like(grid_tth))


def _read_crystal_from_cif(cif_path):
    # create_crystal_from_cif takes no Path, and raises ObjCrystException
    # without the file name for a file with no structure
    try:
        crystal = create_crystal_from_cif(str(cif_path))
    except ObjCrystException:
        raise ValueError(
            f"No crystal structure could be read from {cif_path}. "
            "Please give a CIF file that holds a crystal structure."
        ) from None
    return crystal


# End of file
