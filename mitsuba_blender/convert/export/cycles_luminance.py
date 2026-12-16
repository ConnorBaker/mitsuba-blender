"""Cycles' scene-linear color-to-value conversion for repeated display masks.

A one-part-per-million change in the grayscale coefficient shifts thresholded
ramps after thousands of repeats. Keep the AP0 transformation and the float32
operation order from Cycles 5.3 util/colorspace.cpp, util/transform.h and
scene/shader.cpp. The configured transform is read through Blender's OpenImageIO.
"""
import os

import numpy as np


def _dot(a, b):
    terms = a * b
    return (terms[0] + terms[1]) + terms[2]


def _cross(a, b):
    # Match the rounded product followed by fused subtraction in the AVX2
    # implementation. A binary64 intermediate holds both binary32 products.
    t = a.astype(np.float64) * np.roll(b, -1) - np.roll(a, -1) * b
    return np.roll(t.astype(np.float32), -1)


def _inverse(matrix):
    x, y, z = matrix.T
    row = _cross(y, z)
    inverse = np.stack((row, _cross(z, x), _cross(x, y)))
    # Blender's -freciprocal-math rounds the common reciprocal first.
    return inverse * (np.float32(1.) / _dot(x, row))


def cycles_xyz_to_rgb():
    """Derive Cycles' D65 XYZ to working RGB transform from active OCIO."""
    import bpy
    import OpenImageIO as oiio

    config = os.getenv('OCIO') or bpy.utils.system_resource(
        'DATAFILES', path='colormanagement/config.ocio')
    info = oiio.ColorConfig(config)
    if not all(info.getColorSpaceNameByRole(name)
               for name in ('scene_linear', 'aces_interchange')):
        raise ValueError('The active OCIO configuration needs scene_linear and aces_interchange roles.')
    basis = oiio.ImageBuf(oiio.ImageSpec(3, 1, 3, oiio.FLOAT))
    basis.set_pixels(oiio.ROI.All, np.eye(3, dtype=np.float32)[None])
    colors = oiio.ImageBufAlgo.colorconvert(
        basis, 'scene_linear', 'aces_interchange', colorconfig=config)
    if colors.has_error:
        raise ValueError(colors.geterror())
    to_rgb = _inverse(colors.get_pixels(oiio.FLOAT)[0]).T
    to_aces = _inverse(np.array([[.938280, -.004451, .016628],
                                 [.337369, .729522, -.066890],
                                 [.001174, -.003711, 1.091595]], np.float32))
    return np.array([[_dot(row, col) for col in to_aces.T] for row in to_rgb])


def cycles_luminance():
    """Return the three coefficients of the Cycles color-to-float node."""
    y = _inverse(cycles_xyz_to_rgb())[1]
    if not np.isfinite(y).all() or not (y > 0.).all():
        raise ValueError('Invalid scene-linear luminance coefficients.')
    return tuple(float(v) for v in y)
