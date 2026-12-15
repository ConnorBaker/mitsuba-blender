"""Per-side spectral radiance for constant Blender mesh emission."""

import math
from collections import Counter
from collections.abc import Mapping
from ctypes import c_float
from numbers import Real

import bpy

from .. import ConversionError
from ...compat import uses_nodes
from .spectral_samples import FLOAT_MAX, irregular_spectrum, spectral_samples


def _table(data):
    keys = {'quantity', 'reference_strength', 'wavelengths_nm', 'values'}
    if (not isinstance(data, Mapping) or data.keys() - {'reference_temperature_K'} != keys
            or data['quantity'] != 'radiance'):
        raise ConversionError('Mesh emission requires spectral radiance and its reference_strength.')
    reference = data['reference_strength']
    if (type(reference) not in (float, int)
            or not 1.17549435e-38 <= reference <= FLOAT_MAX):
        raise ConversionError('Mesh reference_strength must be positive and normal in float32.')
    temperature = data.get('reference_temperature_K')
    if ('reference_temperature_K' in data and
            (type(temperature) not in (float, int) or not 1.17549435e-38 <= temperature <= FLOAT_MAX)):
        raise ConversionError('Mesh reference_temperature_K must be positive and normal in float32.')
    wavelengths, values = spectral_samples(data, 'Mesh emission')
    if any(isinstance(data[k], Mapping) or
           any(isinstance(v, bool) or not isinstance(v, Real) for v in data[k])
           for k in ('wavelengths_nm', 'values')):
        raise ConversionError('Mesh spectral samples must be real numbers.')
    if not all(math.isfinite(v) and v >= 0. for v in values) or not any(values):
        raise ConversionError('Mesh radiance must be nonnegative, finite and nonzero.')
    return wavelengths, values, reference, temperature


def _signature(material, data):
    table = _table(data)
    # Revalidate the original graph at serialization. The evaluated RNA
    # wrappers used while walking the dependency graph are no longer valid.
    return material.name, table, _strength(material, table[-1])


def _strength(material, temperature=None):
    tree = material.node_tree if uses_nodes(material) else None
    output = tree.get_output_node('CYCLES') if tree else None
    surface = output.inputs['Surface'] if output else None
    link = surface.links[0] if surface and surface.is_linked else None
    node = link.from_node if link else None
    settings = getattr(material.original, 'mitsuba', None)
    principled = node and node.bl_idname == 'ShaderNodeBsdfPrincipled'
    if (not link or not link.is_valid or link.is_muted or output.mute or node.mute
            or (not principled and node.bl_idname != 'ShaderNodeEmission')
            or any(output.inputs[k].is_linked for k in ('Volume', 'Displacement'))
            or (settings and (settings.materialx_file or settings.use_materialx_opaque_film))):
        raise ConversionError(f'{material.name}: expected direct constant Emission without volume or displacement.')
    if tree.original.animation_data or material.original.animation_data:
        raise ConversionError(f'{material.name}: expected static mesh emission without animation or drivers.')
    inputs = node.inputs
    binding = tuple(x.as_pointer() for x in (output, link, node))
    if principled:
        # Cycles attenuates emission by alpha, sheen and coat before it
        # evaluates the substrate. Keep the exported BSDF intact.
        if (temperature is not None
                or any(s.is_linked for s in inputs) or inputs['Alpha'].default_value != 1.
                or any(inputs[k].default_value for k in
                       ('Coat Weight', 'Sheen Weight', 'Transmission Weight', 'Subsurface Weight'))):
            raise ConversionError(f'{material.name}: expected a static opaque unlayered constant Principled BSDF.')
        strength = inputs['Emission Strength'].default_value
        socket = inputs['Emission Color']
    else:
        if any(s.is_linked for s in inputs if s != inputs['Color']):
            raise ConversionError(f'{material.name}: expected direct constant Emission strength.')
        strength = inputs['Strength'].default_value
        socket = inputs['Color']
    if temperature is None:
        if socket.is_linked:
            raise ConversionError(f'{material.name}: expected direct constant Emission color.')
        color = socket.default_value[:3]
    else:
        from .blackbody import scene_linear
        edge = socket.links[0] if len(socket.links) == 1 else None
        source = edge.from_node if edge else None
        if (not edge or not edge.is_valid or edge.is_muted
                or source.bl_idname != 'ShaderNodeBlackbody' or source.mute
                or edge.from_socket != source.outputs['Color']
                or source.inputs['Temperature'].is_linked):
            raise ConversionError(f'{material.name}: reference_temperature_K needs a direct static Blackbody node.')
        kelvin = source.inputs['Temperature'].default_value
        if kelvin != c_float(temperature).value:
            raise ConversionError(f'{material.name}: Blackbody Temperature differs from reference_temperature_K.')
        # Match only the existing RGB preview. Never generate a spectral
        # distribution from this setting or modify the measured profile.
        color = scene_linear(kelvin)
        binding += edge.as_pointer(), source.as_pointer()
    if (not 1.17549435e-38 <= strength <= FLOAT_MAX or not any(color)
            or not all(0. <= c * strength <= FLOAT_MAX for c in color)):
        raise ConversionError(f'{material.name}: expected positive Emission strength and a nonzero RGB preview.')
    return strength, [c * strength for c in color], binding


class MeasuredMeshEmissions:
    def __init__(self, tables, units_per_meter, spectral_export, material_override, source_layer=None):
        import mitsuba as mi

        if not spectral_export or mi.variant() not in {'cuda_ad_rgb', 'cuda_ad_spectral'}:
            raise ConversionError('Measured mesh emission requires opt-in spectral export with a CUDA variant.')
        if (type(units_per_meter) not in (float, int)
                or not 0. < units_per_meter <= math.sqrt(FLOAT_MAX)):
            raise ConversionError('Measured mesh emission requires a positive scene_units_per_meter.')
        if not isinstance(tables, Mapping) or material_override is not None:
            raise ConversionError('Supply original mesh emission Materials without a material override.')
        self.source_layer = source_layer
        self.tables = {}
        self.slots = {}
        self.shapes = self.counts = None
        for owner, data in tables.items():
            if (not isinstance(owner, bpy.types.Material) or owner.is_evaluated
                    or owner.library is not None or owner.override_library is not None):
                raise ConversionError('Mesh emission requires an original local Blender Material.')
            self.tables[owner.session_uid] = owner.name, _table(data)

    def measures(self, material):
        return material is not None and material.original.session_uid in self.tables

    def placement(self, material, emitter, obj, matrix, moving):
        """Bind only after visibility and the nonempty primitive selection are known."""
        name, (knots, values, reference, temperature) = self.tables[material.original.session_uid]
        if (obj.type != 'MESH' or obj.original.type != 'MESH' or moving or matrix is None
                or not all(math.isfinite(v) for row in matrix for v in row)
                or not 0. < abs(matrix.to_3x3().determinant()) <= FLOAT_MAX):
            raise ConversionError(f'{name}: mesh emission needs a static nonsingular mesh placement.')
        strength, preview, _ = _strength(material, temperature)
        if (not emitter or emitter.get('type') != 'area' or emitter.get('twosided') is not True
                or emitter.get('radiance') != {'type': 'rgb', 'value': preview}):
            raise ConversionError(f'{name}: expected a two-sided constant area emitter.')
        # Match Blender's stored float32 strength exactly, even for JSON 0.1.
        # Radiance already includes the color at this setting, per unit area
        # and per side. No area, RGB, pi, or two-sided multiplier belongs here.
        scale = strength / c_float(reference).value
        scaled = tuple(v * scale for v in values)
        if any(v and not 1.17549435e-38 <= y <= FLOAT_MAX for v, y in zip(values, scaled)):
            raise ConversionError(f'{name}: scaled radiance outside the normal float32 range.')
        spectrum = irregular_spectrum(knots, scaled, name)
        # The material cache shares one emitter across all slots. Give each
        # exported placement its own identity without changing the RGB preview.
        token = emitter.copy()
        self.slots[id(token)] = name, token, spectrum, preview
        return token

    def apply(self, data):
        self.counts = None
        if self.source_layer is not None and self.source_layer.material_override is not None:
            raise ConversionError('Measured mesh emission cannot use a layer material override.')
        output = data.copy()
        pending = self.slots.copy()
        shapes = {}
        counts = Counter()
        packed = Counter((s.get('filename'), s.get('index')) for s in data.values()
                         if isinstance(s, dict) and s.get('type') == 'packed')
        for key, shape in data.items():
            emitter = shape.get('emitter') if isinstance(shape, dict) else None
            ident = id(emitter)
            if ident not in self.slots:
                continue
            mesh = shape.get('filename'), shape.get('index')
            if (ident not in pending or shape.get('type') != 'packed' or packed[mesh] != 1
                    or emitter.get('type') != 'area' or emitter.get('twosided') is not True):
                raise ConversionError('Expected one packed shape per measured two-sided mesh emitter.')
            name, _, spectrum, preview = pending.pop(ident)
            if emitter.get('radiance') != {'type': 'rgb', 'value': preview}:
                raise ConversionError(f'{name}: measured mesh emission preview changed after conversion.')
            counts[name] += 1
            transform = tuple(map(tuple, shape['to_world'].matrix))
            shapes[ident] = (key, id(shape), mesh, transform, shape.get('visibility'), shape['bsdf']['id'])
            output[key] = {**shape, 'emitter': {**emitter, 'radiance': spectrum.copy()}}
        missing = {name for name, _ in self.tables.values()} - counts.keys()
        if missing or pending or (self.shapes is not None and self.shapes != shapes):
            raise ConversionError(f'Measured mesh emission lost an exact placement. Missing materials: {sorted(missing)}.')
        self.shapes, self.counts = shapes, counts
        return output

    def placement_counts(self):
        if self.counts is None:
            raise ConversionError('Convert the scene before counting measured mesh emission.')
        return dict(self.counts)
