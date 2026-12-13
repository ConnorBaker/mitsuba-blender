"""Cycles Blackbody for constant inputs in the configured scene working space."""

from bisect import bisect_right
import math

from mathutils import Color

from .. import ConversionError


def scene_linear(kelvin, *, clamp=True):
    # Use the paired renderer's Cycles coefficients. Its GPU texture
    # clamps to Rec.709. Here Blender converts before clipping, including
    # for a custom scene-linear gamut. No temporary Light datablocks
    # can be created while rendering an evaluated depsgraph.
    from mitsuba.python.plugins.textures import blender_color as fit

    t = float(kelvin)
    if not math.isfinite(t):
        raise ConversionError('Blackbody requires a finite temperature.')
    if t < 800.:
        raw = fit.BLACKBODY_BELOW
    elif t >= 12000.:
        raw = fit.BLACKBODY_ABOVE
    else:
        i = bisect_right(fit.BLACKBODY_KNOTS, t)
        r, g, b = fit.BLACKBODY_TABLE_R[i], fit.BLACKBODY_TABLE_G[i], fit.BLACKBODY_TABLE_B[i]
        raw = (r[0] / t + r[1] * t + r[2],
               g[0] / t + g[1] * t + g[2],
               ((b[0] * t + b[1]) * t + b[2]) * t + b[3])
    result = Color(raw).from_rec709_linear_to_scene_linear()
    # Principled Volume uses the signed fit, including out-of-gamut blue.
    return tuple(max(0., c) for c in result) if clamp else tuple(result)
