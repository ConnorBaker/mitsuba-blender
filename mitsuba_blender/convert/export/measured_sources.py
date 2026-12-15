"""Calibrated source spectra over existing RGB-authored light placements."""

import math
from collections.abc import Mapping
from ctypes import c_float

import bpy

from .. import ConversionError
from ...compat import uses_nodes

# Plugin, spectrum socket, and the required SI radiometric quantity.
_ROLES = {
    'POINT': ('point', 'intensity', 'radiant_intensity'),
    'SPOT': ('spot', 'intensity', 'radiant_intensity'),
    'AREA': ('area', 'radiance', 'radiance'),
    'SUN': ('directional', 'irradiance', 'irradiance'),
    'WORLD': ('constant', 'radiance', 'radiance'),
}
_FLOAT_MAX = 3.40282346e38


def _table(data):
    if not isinstance(data, Mapping) or data.keys() != {'wavelengths_nm', 'values', 'quantity'}:
        raise ConversionError('Measured sources require wavelengths_nm, values, and quantity.')
    try:
        if any(isinstance(data[key], (str, bytes)) for key in ('wavelengths_nm', 'values')):
            raise ValueError
        # Irregular spectra on CUDA require distinct knots after float32 conversion.
        wavelengths = tuple(c_float(float(w)).value for w in data['wavelengths_nm'])
        values = tuple(map(float, data['values']))
    except (TypeError, ValueError, OverflowError) as error:
        raise ConversionError('Measured source wavelengths and values must be numeric sequences.') from error
    if (len(wavelengths) < 2 or len(wavelengths) != len(values)
            or not all(math.isfinite(w) and w > 0. for w in wavelengths)
            or any(a >= b for a, b in zip(wavelengths, wavelengths[1:]))):
        raise ConversionError('Measured sources require matching, strictly increasing positive wavelength knots.')
    if not all(math.isfinite(v) and v >= 0. for v in values) or not any(values):
        raise ConversionError('Measured sources require a finite nonnegative spectrum with positive power.')
    return wavelengths, values


def _check_light_nodes(light):
    tree = light.node_tree if uses_nodes(light) else None
    output = tree.get_output_node('CYCLES') if tree else None
    if output is None or not output.inputs['Surface'].is_linked:
        return
    shader = output.inputs['Surface'].links[0].from_node
    if shader.bl_idname != 'ShaderNodeEmission' or any(socket.is_linked for socket in shader.inputs):
        raise ConversionError('Measured sources require a plain light or direct constant Emission shader.')


class MeasuredSources:
    def __init__(self, sources, units_per_meter, spectral_export):
        if not isinstance(sources, Mapping):
            raise ConversionError('Measured sources require a mapping keyed by exact light Objects or the World.')
        import mitsuba as mi

        if not spectral_export or mi.variant() not in {'cuda_ad_rgb', 'cuda_ad_spectral'}:
            raise ConversionError('Measured sources require opt-in spectral export with a CUDA RGB or spectral variant.')
        if (not isinstance(units_per_meter, (int, float))
                or not math.isfinite(units_per_meter) or not 0. < units_per_meter <= math.sqrt(_FLOAT_MAX)):
            raise ConversionError('Measured sources require finite positive scene_units_per_meter.')
        self.units_per_meter = units_per_meter
        self.pending = {}
        self.bound = {}
        for owner, data in sources.items():
            if isinstance(owner, bpy.types.World):
                role = 'WORLD'
            elif isinstance(owner, bpy.types.Object) and owner.type == 'LIGHT':
                role = owner.data.type
                if owner.data.library is not None or owner.data.override_library is not None:
                    raise ConversionError('Measured sources require local light data.')
                _check_light_nodes(owner.data)
            else:
                raise ConversionError('Use exact original light Objects or the original World as measured source keys.')
            if owner.is_evaluated or owner.library is not None or owner.override_library is not None:
                raise ConversionError('Measured sources require exact local original datablocks.')
            if role not in _ROLES:
                raise ConversionError(f'{owner.name_full}: unsupported measured source type {role!r}.')
            wavelengths, values = _table(data)
            if data['quantity'] != _ROLES[role][2]:
                raise ConversionError(f'{owner.name_full}: measured {role} requires {_ROLES[role][2]}.')
            self.pending[owner.session_uid] = owner.name_full, role, wavelengths, values

    def bind(self, owner, params, instance=None):
        key = owner.original.session_uid
        if key in self.bound:
            raise ConversionError(f'{owner.name_full}: measured source has more than one exported placement.')
        entry = self.pending.get(key)
        if entry is None:
            return
        name, role, wavelengths, values = entry
        if instance is not None and instance.is_instance:
            raise ConversionError(f'{name}: measured light requires a non-instanced placement.')
        if params is None:
            raise ConversionError(f'{name}: measured source needs a visible, exported nonzero RGB preview.')
        plugin, field, quantity = _ROLES[role]
        target = params.get('emitter', {}) if role == 'AREA' else params
        if target.get('type') != plugin:
            raise ConversionError(f'{name}: measured {role} requires a stock {plugin} emitter.')
        scale = self.units_per_meter ** 2 if quantity == 'radiant_intensity' else 1.
        if instance is not None:
            transform = instance.matrix_world.to_3x3()
            determinant = transform.determinant()
            if not math.isfinite(determinant) or determinant <= 0.:
                raise ConversionError(f'{name}: measured lights require a positive nonsingular placement.')
            if role in {'SPOT', 'SUN'}:
                x, y, z = transform.normalized().col
                if max(abs(x.dot(y)), abs(x.dot(z)), abs(y.dot(z))) > 1e-6:
                    raise ConversionError(f'{name}: measured directional lights require orthogonal axes.')
                widths = [axis.length for axis in transform.col]
                if role == 'SPOT' and max(widths) > min(widths) * (1. + 1e-6):
                    raise ConversionError(f'{name}: measured Spot requires uniform object scale.')
        if role == 'SUN':
            # Directional samples uniformly over its cone. Convert its
            # cosine-independent weight to known normal-plane irradiance.
            scale /= (1. + math.cos(math.radians(params.get('angle', 0.)) / 2.)) / 2.
        scaled = tuple(c_float(v * scale).value for v in values)
        integral = sum((a + b) * .5 * (xb - xa)
                       for a, b, xa, xb in zip(scaled, scaled[1:], wavelengths, wavelengths[1:]))
        if not 1.17549435e-38 <= integral <= _FLOAT_MAX or max(scaled) > _FLOAT_MAX:
            raise ConversionError(f'{name}: scaled spectrum is outside the finite float32 sampling range.')
        spectrum = {'type': 'irregular', 'wavelengths': ' '.join(map(str, wavelengths)),
                    'values': ' '.join(map(str, scaled))}
        self.bound[key] = name, params, field, spectrum
        del self.pending[key]

    def apply(self, data):
        if self.pending:
            names = sorted(entry[0] for entry in self.pending.values())
            raise ConversionError(f'Measured sources were not exported: {", ".join(names)}.')
        keys = {id(value): key for key, value in data.items()}
        output = data.copy()
        for name, params, field, spectrum in self.bound.values():
            key = keys.get(id(params))
            if key is None:
                raise ConversionError(f'{name}: measured source lost its exact exported placement.')
            if 'emitter' in params:
                output[key] = {**params, 'emitter': {**params['emitter'], field: spectrum}}
            else:
                output[key] = {**params, field: spectrum}
        return output
