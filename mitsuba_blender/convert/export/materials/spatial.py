"""Procedural Field expressions matching Cycles' kernel/svm spatial nodes."""

import math

from ... import ConversionError
from . import fields, texture_converter
from ._resolve import eval_color, eval_float, eval_vector
from .textures import _math


def checker(ctx, ref, output):
    inputs = ref.node.inputs
    vector = fields._procedural_coordinate(ctx, ref)
    scale = eval_float(ctx, inputs['Scale'], stack=ref.stack)
    # checker.h adjusts *after* scaling, including for negative coordinates.
    # The parity alone drives Fac. Neither color input is needed in that case.
    expression = (
        'tmp[0] = fmod(abs(floor((in[0] * in[1] + 0.000001) * 0.999999)), 2); '
        'tmp[1] = fmod(tmp[0].r + tmp[0].g + tmp[0].b, 2); ')
    if output.identifier == 'Fac':
        return _math(expression + 'tmp[1]', vector, scale)
    return _math(expression + 'tmp[1] ? in[2] : in[3]', vector, scale,
                 eval_color(ctx, inputs['Color1'], stack=ref.stack),
                 eval_color(ctx, inputs['Color2'], stack=ref.stack))


@texture_converter('VECTOR_ROTATE')
def convert_vector_rotate(ctx, ref, output):
    node = ref.node
    inputs = node.inputs
    vector = eval_vector(ctx, inputs['Vector'], stack=ref.stack)
    center = eval_vector(ctx, inputs['Center'], stack=ref.stack)

    if node.rotation_type == 'EULER_XYZ':
        # Unit scale and zero location make TEXTURE the inverse rotation.
        fields._require('mapping')
        rotation = {
            'type': 'mapping',
            'vector_type': 'TEXTURE' if node.invert else 'VECTOR',
            'rotation': fields.vector(ctx, inputs['Rotation'], ref.stack),
            'vector': _math('in[0] - in[1]', vector, center),
        }
        return _math('in[0] + in[1]', rotation, center)

    if node.rotation_type == 'AXIS_ANGLE':
        axis = eval_vector(ctx, inputs['Axis'], stack=ref.stack)
    else:
        axes = {'X_AXIS': (1, 0, 0), 'Y_AXIS': (0, 1, 0), 'Z_AXIS': (0, 0, 1)}
        if node.rotation_type not in axes:
            raise ConversionError(f'Unsupported Vector Rotate mode "{node.rotation_type}".')
        axis = axes[node.rotation_type]
    angle = eval_float(ctx, inputs['Angle'], stack=ref.stack)
    # Rodrigues' formula with the zero-axis identity from vector_rotate.h.
    sine = '-sin(in[3])' if node.invert else 'sin(in[3])'
    return _math(
        'tmp[0] = in[0] - in[1]; '
        'tmp[1] = sqrt(3 * mean(in[2] * in[2])); '
        'tmp[2] = in[2] / (tmp[1] == 0 ? 1 : tmp[1]); '
        f'tmp[3] = cos(in[3]); tmp[4] = {sine}; '
        'tmp[5] = rgb(tmp[2].g * tmp[0].b - tmp[2].b * tmp[0].g, '
        '             tmp[2].b * tmp[0].r - tmp[2].r * tmp[0].b, '
        '             tmp[2].r * tmp[0].g - tmp[2].g * tmp[0].r); '
        'tmp[1] == 0 ? in[0] : in[1] + tmp[3] * tmp[0] + tmp[4] * tmp[5] '
        '+ (1 - tmp[3]) * tmp[2] * (3 * mean(tmp[2] * tmp[0]))',
        vector, center, axis, angle)


@texture_converter('NORMAL')
def convert_normal(ctx, ref, output):
    direction = ref.node.outputs['Normal'].default_value
    length = math.hypot(*direction)
    if length == 0:
        raise ConversionError('The Normal node direction cannot be zero.')
    direction = tuple(x / length for x in direction)
    if output.identifier == 'Normal':
        return _math('in[0]', direction)
    normal = eval_vector(ctx, ref.node.inputs['Normal'], stack=ref.stack)
    return _math(
        'tmp[0] = sqrt(3 * mean(in[1] * in[1])); '
        '3 * mean(in[0] * in[1]) / (tmp[0] == 0 ? 1 : tmp[0])',
        direction, normal)


@texture_converter('FRESNEL')
def convert_fresnel(ctx, ref, output):
    inputs = ref.node.inputs
    ior = eval_float(ctx, inputs['IOR'], stack=ref.stack)
    normal = (eval_vector(ctx, inputs['Normal'], stack=ref.stack)
              if inputs['Normal'].is_linked else fields.geometry(ctx, 'Normal'))
    # kernel/svm/fresnel.h and kernel/closure/bsdf_util.h. A linked normal is
    # already in Blender world space. Backfacing refers to the original frame.
    # Sum components directly. Rounding a dot product through mean() can
    # change the total internal reflection decision near the critical angle.
    return _math(
        'tmp[0] = max(in[0], 0.00001); '
        'tmp[1] = in[1] ? 1 / tmp[0] : tmp[0]; '
        'tmp[2] = in[2] * in[3]; '
        'tmp[3] = abs(tmp[2].r + tmp[2].g + tmp[2].b); '
        'tmp[4] = tmp[1] * tmp[1] - 1 + tmp[3] * tmp[3]; '
        'tmp[5] = sqrt(max(tmp[4], 0)); '
        'tmp[6] = tmp[4] > 0 ? (tmp[5] - tmp[3]) / (tmp[5] + tmp[3]) : 0; '
        'tmp[7] = tmp[4] > 0 ? (tmp[3] * (tmp[5] + tmp[3]) - 1) / '
        '(tmp[3] * (tmp[5] - tmp[3]) + 1) : 0; '
        'tmp[4] > 0 ? 0.5 * tmp[6] * tmp[6] * (1 + tmp[7] * tmp[7]) : 1',
        ior, fields.geometry(ctx, 'Backfacing'), fields.geometry(ctx, 'Incoming'), normal)
