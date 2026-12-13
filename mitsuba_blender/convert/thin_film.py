"""Keep the Fourier color matching functions in the scene's linear gamut."""

import math

from mathutils import Color

from . import ConversionError


def color_matrix():
    # mathutils.Color reads Blender's configured XYZ D65 transform.
    # Sample its columns, then serialize rows in the renderer's order.
    rows = zip(*(Color(axis).from_xyz_d65_to_scene_linear()
                 for axis in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))))
    return tuple(v for row in rows for v in row)


def check_working_space(props):
    if 'thin_film_xyz_to_rgb' in props:
        matrix = tuple(float(v) for v in props['thin_film_xyz_to_rgb'].split(','))
    else:
        # Paired standalone defaults to linear Rec.709.
        matrix = (3.2409699, -1.5373832, -.4986108,
                  -.9692436, 1.8759675, .0415551,
                  .0556301, -.2039770, 1.0569715)
    if len(matrix) != 9 or not all(math.isclose(a, b, abs_tol=2.e-5, rel_tol=2.e-5)
                                  for a, b in zip(matrix, color_matrix())):
        raise ConversionError('The thin-film color matrix differs from the Blender working space.')
