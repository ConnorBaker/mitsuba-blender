"""Export Blender's evaluated CurveMapping and ColorRamp tables to paired Fields."""

import math

from ... import ConversionError
from . import texture_converter
from ._resolve import _color_constant, eval_color, eval_float, eval_vector
from .fields import _require


# Cycles intern/cycles/kernel/types.h and blender/util.h. Both endpoints
# participate, so there are 257 values over 256 intervals.
_INTERVALS = 256


def _table(rows):
    # Nine significant digits retain the float32 values through dict and XML
    # conversion. Whitespace is part of the existing Field plugin protocol.
    def encode(value):
        if not math.isfinite(value):
            raise ConversionError('Curve mapping produced a nonfinite sample.')
        return format(value, '.9g')
    return ' '.join(encode(value) for row in rows for value in row)


def _sample_mapping(mapping, channels, combined):
    import numpy as np

    mapping.update()
    curves = [mapping.curves[i] for i in range(channels + int(combined))]
    x0 = min(c.points[0].location[0] for c in curves)
    x1 = max(c.points[-1].location[0] for c in curves)
    if not math.isfinite(x0) or not math.isfinite(x1) or x0 >= x1:
        raise ConversionError('Curve mapping needs a finite, increasing input range.')
    # Compute in single precision like Cycles. The combined RGB curve feeds
    # the individual channels. Vector curves use the same lookup without it.
    xs = np.arange(_INTERVALS + 1, dtype=np.float32) / np.float32(_INTERVALS)
    xs = np.float32(x0) + xs * np.float32(x1 - x0)

    def sample(x):
        if combined:
            x = mapping.evaluate(curves[3], x)
        return tuple(mapping.evaluate(c, x) for c in curves[:channels])

    return {'table': _table(sample(float(x)) for x in xs),
            'min_x': x0, 'max_x': x1,
            'extrapolate': mapping.extend == 'EXTRAPOLATED'}


@texture_converter('CURVE_FLOAT', 'CURVE_VEC')
def convert_curve(ctx, ref, output):
    node = ref.node
    single = node.type == 'CURVE_FLOAT'
    plugin = 'float_curve' if single else 'rgb_curve'
    _require(plugin)
    factor = node.inputs['Factor' if single else 'Fac']
    params = {'type': plugin, 'factor': eval_float(ctx, factor, stack=ref.stack)}
    if single:
        params['value'] = eval_float(ctx, node.inputs['Value'], stack=ref.stack)
    elif node.type == 'CURVE_VEC':
        v = eval_vector(ctx, node.inputs['Vector'], stack=ref.stack)
        params['color'] = v if isinstance(v, dict) else _color_constant(ctx, v)
    else:
        params['color'] = eval_color(ctx, node.inputs['Color'], stack=ref.stack)
    params.update(_sample_mapping(node.mapping, 1 if single else 3, node.type == 'CURVE_RGB'))
    return params


def convert_ramp(ctx, ref, output):
    _require('color_ramp')
    ramp = ref.node.color_ramp
    samples = (ramp.evaluate(i / _INTERVALS) for i in range(_INTERVALS + 1))
    return {'type': 'color_ramp', 'table': _table(samples),
            'fac': eval_float(ctx, ref.node.inputs['Fac'], stack=ref.stack),
            'interpolate': ramp.interpolation != 'CONSTANT', 'output': output.identifier}
