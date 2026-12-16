"""Per-side spectral radiance for Blender mesh emission."""

import math
from pathlib import Path
from collections import Counter
from collections.abc import Mapping
from ctypes import c_float
from numbers import Real

import bpy
from mathutils import Color

from .. import ConversionError
from ...compat import uses_nodes
from .spectral_samples import FLOAT_MAX, irregular_spectrum, spectral_samples


def _require_linear_rec709(name):
    # The image fields decode sRGB into linear Rec.709, and the calibration
    # is keyed to the scene's RGB axes. Blender exposes that matrix on Color.
    axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    if (not hasattr(Color, 'from_rec709_linear_to_scene_linear')
            or any(tuple(Color(axis).from_rec709_linear_to_scene_linear()) != axis for axis in axes)):
        raise ConversionError(f'{name}: measured RGB drive requires a linear Rec.709 scene space.')


def _table(data):
    keys = {'quantity', 'reference_strength', 'wavelengths_nm'}
    if (not isinstance(data, Mapping) or data.get('quantity') != 'radiance'
            or data.keys() - keys - {'mix_input'} not in ({'values'}, {'values', 'reference_temperature_K'}, {'primaries'})
            or not keys <= data.keys()):
        raise ConversionError('Mesh emission requires spectral radiance and its reference_strength.')
    mix = data.get('mix_input')
    if 'mix_input' in data and (type(mix) is not int or mix not in (1, 2)):
        raise ConversionError('Measured mix_input requires Emission on socket 1 or 2.')
    reference = data['reference_strength']
    if (type(reference) not in (float, int)
            or not 1.17549435e-38 <= reference <= FLOAT_MAX):
        raise ConversionError('Mesh reference_strength must be positive and normal in float32.')
    temperature = data.get('reference_temperature_K')
    if ('reference_temperature_K' in data and
            (type(temperature) not in (float, int) or not 1.17549435e-38 <= temperature <= FLOAT_MAX)):
        raise ConversionError('Mesh reference_temperature_K must be positive and normal in float32.')
    if 'primaries' in data:
        rgb = data['primaries']
        if not isinstance(rgb, Mapping) or rgb.keys() != {'r', 'g', 'b'}:
            raise ConversionError('Mesh primaries require all three linear drive spectra r, g, b.')
        channels = tuple(rgb[c] for c in 'rgb')
    else:
        channels = (data['values'],)
    curves = tuple(_curve(data['wavelengths_nm'], v) for v in channels)
    return curves[0][0], tuple(v for _, v in curves), reference, temperature, mix


def _curve(wavelengths, values):
    data = {'wavelengths_nm': wavelengths, 'values': values}
    wavelengths, values = spectral_samples(data, 'Mesh emission')
    if any(isinstance(data[k], Mapping) or
           any(isinstance(v, bool) or not isinstance(v, Real) for v in data[k])
           for k in ('wavelengths_nm', 'values')):
        raise ConversionError('Mesh spectral samples must be real numbers.')
    if not all(math.isfinite(v) and v >= 0. for v in values) or not any(values):
        raise ConversionError('Mesh radiance must be nonnegative, finite and nonzero.')
    return wavelengths, values


def _signature(material, data):
    table = _table(data)
    # Revalidate the original graph at serialization. The evaluated RNA
    # wrappers used while walking the dependency graph are no longer valid.
    return material.name, table, _strength(material, table[3], len(table[1]) == 3, table[4])


def _static_image(image, name):
    if (image.is_dirty or image.library or image.override_library or getattr(image, 'animation_data', None)
            or not (image.has_data if image.packed_file
                    else Path(bpy.path.abspath(image.filepath_raw)).is_file())):
        raise ConversionError(f'{name}: expected a static local image with its own file or packed data.')


def _image_drive(inputs, binding, name):
    from .materials.textures import uses_straight_srgb
    links = [inputs[k].links for k in ('Emission Color', 'Alpha')]
    if not all(len(group) == 1 and group[0].is_valid and not group[0].is_muted for group in links):
        raise ConversionError(f'{name}: primaries require linked image Color and Alpha.')
    color, alpha = (group[0] for group in links)
    tex = color.from_node
    if (tex.bl_idname != 'ShaderNodeTexImage' or tex.mute or alpha.from_node != tex
            or color.from_socket != tex.outputs['Color'] or alpha.from_socket != tex.outputs['Alpha']
            or tex.inputs['Vector'].is_linked or tex.projection != 'FLAT'
            or tex.interpolation not in {'Closest', 'Linear'} or not uses_straight_srgb(tex)):
        raise ConversionError(f'{name}: expected a direct straight-alpha sRGB RGBA8 PNG on the render UVs.')
    image = tex.image.original
    _static_image(image, name)
    strength = inputs['Emission Strength']
    if (strength.is_linked or not 1.17549435e-38 <= strength.default_value <= FLOAT_MAX
            or any(inputs[k].is_linked or inputs[k].default_value for k in
                   ('Coat Weight', 'Sheen Weight', 'Transmission Weight', 'Subsurface Weight'))):
        raise ConversionError(f'{name}: primaries require positive constant Strength and no overlying layers.')
    source = image.name_full, tex.extension, tex.interpolation
    binding += tuple(s.as_pointer() for s in (color, alpha, tex, image))
    return strength.default_value, source, binding + (image.filepath_raw,)


def _display_drive(inputs, binding, name, weight):
    """Opaque sRGB display image, optionally gated by static RGB masks."""
    from .materials.textures import image_colorspace
    images = []

    def require(valid):
        if not valid:
            raise ConversionError(f'{name}: expected a static display image with bounded RGB masks.')

    def visit(socket, allowed):
        if not socket.is_linked:
            value = socket.default_value
            values = (value,) if socket.type == 'VALUE' else tuple(value)
            require(all(0. <= v <= 1. for v in values))
            return values
        edge = socket.links[0]
        node = edge.from_node
        kind = node.type
        output = edge.from_socket.name
        require(len(socket.links) == 1 and edge.is_valid and not edge.is_muted
                and not node.mute and kind in allowed)
        key = (edge.as_pointer(), node.as_pointer(), output)
        if kind == 'TEX_IMAGE':
            image = node.image.original if node.image else None
            require(output == 'Color' and not node.inputs['Vector'].is_linked
                    and node.projection == 'FLAT' and node.extension == 'REPEAT'
                    and node.interpolation == 'Linear' and image and image.source == 'FILE'
                    and image.file_format in {'JPEG', 'PNG'} and not image.is_float
                    and image.depth == 24 and image.alpha_mode == 'STRAIGHT'
                    and image_colorspace(image) == 'sRGB')
            _static_image(image, name)
            images.append(image.name_full)
            return key + (image.as_pointer(), image.filepath_raw)
        if kind == 'MIX':
            require(node.data_type == 'RGBA' and node.blend_type in {'MIX', 'MULTIPLY'}
                    and node.clamp_factor and not node.clamp_result)
            return key + (node.blend_type, *(visit(s, colors) for s in node.inputs if s.enabled))
        if kind == 'VALTORGB':
            ramp = node.color_ramp
            stops = tuple((e.position, tuple(e.color)) for e in ramp.elements)
            require(ramp.interpolation in {'LINEAR', 'CONSTANT'} and ramp.color_mode == 'RGB'
                    and all(0. <= v <= 1. for _, c in stops for v in c))
            return key + (ramp.interpolation, stops, visit(node.inputs[0], {'MATH', 'TEX_GRADIENT'}))
        if kind == 'MATH':
            scale = node.inputs[1]
            require(node.operation in {'MULTIPLY', 'MODULO'} and not scale.is_linked
                    and 0. < scale.default_value <= FLOAT_MAX)
            kinds = {'TEX_GRADIENT'} if node.operation == 'MULTIPLY' else {'MATH'}
            return key + (node.operation, node.use_clamp, scale.default_value, visit(node.inputs[0], kinds))
        if kind == 'TEX_GRADIENT':
            require(node.gradient_type == 'LINEAR')
            vector = node.inputs['Vector']
            return key + ((visit(vector, {'MAPPING', 'TEX_COORD'}) if vector.is_linked else 'Generated'),)
        if kind == 'MAPPING':
            require(not any(s.is_linked for s in node.inputs[1:])
                    and list(node.inputs['Location'].default_value) == [0.] * 3
                    and list(node.inputs['Rotation'].default_value) == [0.] * 3
                    and list(node.inputs['Scale'].default_value) == [1.] * 3)
            return key + (node.vector_type, visit(node.inputs['Vector'], {'TEX_COORD'}))
        require(kind == 'TEX_COORD' and output == 'UV' and not node.from_instancer)
        return key

    colors = {'MIX', 'TEX_IMAGE', 'VALTORGB'}
    graph = visit(inputs['Color'], colors)
    strength = inputs['Strength']
    require(len(images) == 1 and not strength.is_linked
            and 1.17549435e-38 <= strength.default_value <= FLOAT_MAX)
    return strength.default_value, images[0], binding + (graph,), weight


def _display_field(preview, key, images, uvs, strength, mix, weight):
    """Preserve the exact RGB mask and apply the sRGB transfer after filtering."""
    import numpy as np
    from .materials.textures import _FLIP, _math, _to_uv_param
    if uvs is None or not np.isfinite(uvs).all() or key not in images:
        raise ConversionError(f'{key}: display emission requires an image and finite mesh UVs.')
    path, raw, dirty = images[key]
    if raw or dirty or not isinstance(preview, dict) or 'in0' not in preview:
        raise ConversionError(f'{key}: expected unmodified display emission.')
    graph = preview['in0']
    if strength != 1.:
        if not isinstance(graph, dict) or 'in0' not in graph:
            raise ConversionError(f'{key}: display image or strength missing.')
        graph = _math('in[0] * in[1]', graph['in0'], strength)
    branches = [graph, [0.] * 3]
    if mix == 2:
        branches.reverse()
    if preview != _math('lerp(in[0], in[1], clip(in[2], 0, 1))', *branches, weight):
        raise ConversionError(f'{key}: display strength or Mix Shader factor changed.')
    expected = dict(type='bitmap', filename=path, to_uv=_to_uv_param(_FLIP))
    count = 0
    gray = None

    def decode(node):
        nonlocal count, gray
        if not isinstance(node, dict):
            return node
        if (node.get('type') == 'math' and node.get('expr') == 'luminance(in[0])'
                and node.get('in0', {}).get('type') == 'gradient'):
            # A Color output feeding a Math socket traverses Cycles' color
            # conversion even though Gradient replicates one scalar.
            if gray is None:
                from .cycles_luminance import cycles_luminance
                try:
                    gray = cycles_luminance()
                except (ImportError, RuntimeError, ValueError) as error:
                    raise ConversionError(f'{key}: unknown display luminance transform.') from error
            return _math('fma(in[0], in[3], fma(in[0], in[1], in[0] * in[2]))', node['in0'], *gray)
        if node == expected:
            count += 1
            return _math('in[0] <= 0.04045 ? in[0] / 12.92 : pow((in[0] + 0.055) / 1.055, 2.4)',
                         dict(node, raw=True))
        return {k: decode(v) for k, v in node.items()}

    drive = decode(preview)
    if count != 1:
        raise ConversionError(f'{key}: expected one matching display image.')
    return drive


def _mixed(node, mix, name, primary):
    if node.bl_idname != 'ShaderNodeMixShader' or not all(
            len(s.links) == 1 and s.links[0].is_valid and not s.links[0].is_muted
            and not s.links[0].from_node.mute for s in node.inputs[1:3]):
        raise ConversionError(f'{name}: expected two linked Mix Shader inputs.')
    emission = node.inputs[mix].links[0].from_node
    other = node.inputs[3 - mix].links[0].from_node
    if (emission.bl_idname != 'ShaderNodeEmission'
            or other.type not in {'BSDF_DIFFUSE', 'BSDF_TRANSLUCENT', 'BSDF_GLOSSY'}):
        raise ConversionError(f'{name}: expected one Emission and one nonemissive BSDF.')
    links = tuple(s.links[0].as_pointer() for s in node.inputs[1:3])
    links += (emission.as_pointer(), other.as_pointer())
    factor = node.inputs[0]
    if primary:
        if factor.is_linked or not 0. < factor.default_value < 1.:
            raise ConversionError(f'{name}: display Mix Shader requires a constant factor between zero and one.')
        return emission, factor.default_value, links
    if len(factor.links) != 1 or not factor.links[0].is_valid or factor.links[0].is_muted:
        raise ConversionError(f'{name}: expected a linked Facing Mix Shader.')
    control = factor.links[0]
    layer = control.from_node
    if (layer.mute or layer.bl_idname != 'ShaderNodeLayerWeight' or control.from_socket != layer.outputs['Facing']
            or any(s.is_linked for s in layer.inputs)
            or not 0. <= layer.inputs['Blend'].default_value <= 1.):
        raise ConversionError(f'{name}: expected one Emission and an unmapped Layer Weight Facing mask.')
    weight = dict(type='layer_weight', weight_type='FACING', blend=layer.inputs['Blend'].default_value)
    return emission, weight, links + (control.as_pointer(), layer.as_pointer())


def _strength(material, temperature=None, primaries=False, mix=None):
    tree = material.node_tree if uses_nodes(material) else None
    output = tree.get_output_node('CYCLES') if tree else None
    surface = output.inputs['Surface'] if output else None
    link = surface.links[0] if surface and surface.is_linked else None
    node = link.from_node if link else None
    if primaries:
        _require_linear_rec709(material.name)
    settings = getattr(material.original, 'mitsuba', None)
    if (not link or not link.is_valid or link.is_muted or output.mute or node.mute
            or any(output.inputs[k].is_linked for k in ('Volume', 'Displacement'))
            or (settings and (settings.materialx_file or settings.use_materialx_opaque_film))):
        raise ConversionError(f'{material.name}: expected direct constant Emission without volume or displacement.')
    if tree.original.animation_data or material.original.animation_data:
        raise ConversionError(f'{material.name}: expected static mesh emission without animation or drivers.')
    binding = tuple(x.as_pointer() for x in (output, link, node))
    weight = None
    if mix is not None:
        node, weight, links = _mixed(node, mix, material.name, primaries)
        binding += links
    inputs = node.inputs
    principled = node.bl_idname == 'ShaderNodeBsdfPrincipled'
    if not principled and node.bl_idname != 'ShaderNodeEmission':
        raise ConversionError(f'{material.name}: expected direct constant Emission or Principled BSDF.')
    if primaries:
        if mix is not None:
            return _display_drive(inputs, binding, material.name, weight)
        if not principled:
            raise ConversionError(f'{material.name}: primaries require a direct Principled BSDF.')
        return (*_image_drive(inputs, binding, material.name), None)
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
    return strength, [c * strength for c in color], binding, weight


def _spectrum(knots, values, scale, name):
    scaled = tuple(v * scale for v in values)
    if any(v and not 1.17549435e-38 <= y <= FLOAT_MAX for v, y in zip(values, scaled)):
        raise ConversionError(f'{name}: scaled radiance outside the normal float32 range.')
    return irregular_spectrum(knots, scaled, name)


def _drive_graph(source, strength, images, uvs):
    import numpy as np
    from .materials.textures import _FLIP, _math, _to_uv_param
    key, extension, interpolation = source
    if uvs is None or not np.isfinite(uvs).all() or key not in images:
        raise ConversionError(f'{key}: calibrated image emission requires a texture and finite render UVs.')
    path, raw, dirty = images[key]
    if raw or dirty:
        raise ConversionError(f'{key}: expected an unmodified sRGB image.')
    field = dict(type='blender_image', filename=path, raw=False,
                 extension=extension, interpolation=interpolation, to_uv=_to_uv_param(_FLIP))
    color = dict(field, output='Color', unassociate_srgb=True)
    alpha = _math('clip(in[0], 0, 1)', dict(field, output='Alpha'))
    if strength != 1.:
        color = _math('in[0] * in[1]', color, strength)
    return _math('in[0] * in[1]', color, alpha)


def _copy_field(data):
    if isinstance(data, dict):
        return {k: _copy_field(v) for k, v in data.items()}
    if hasattr(data, 'matrix'):
        return type(data)(data.matrix)
    return data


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

    def placement(self, material, emitter, obj, matrix, moving, *, images=None, uvs=None):
        """Bind only after visibility and the nonempty primitive selection are known."""
        name, (knots, curves, reference, temperature, mix) = self.tables[material.original.session_uid]
        if (obj.type != 'MESH' or obj.original.type != 'MESH' or moving or matrix is None
                or not all(math.isfinite(v) for row in matrix for v in row)
                or not 0. < abs(matrix.to_3x3().determinant()) <= FLOAT_MAX):
            raise ConversionError(f'{name}: mesh emission needs a static nonsingular mesh placement.')
        primary = len(curves) == 3
        strength, source, _, weight = _strength(material, temperature, primary, mix)
        reference = c_float(reference).value
        if primary:
            # The converted RGB graph already includes Strength and coverage.
            # Each supplied curve is per unit drive at reference_strength.
            if mix is not None:
                preview = _copy_field((emitter or {}).get('radiance'))
                drive = _display_field(preview, source, images or {}, uvs, strength, mix, weight)
            else:
                drive = preview = _drive_graph(source, strength, images or {}, uvs)
            spectra = {'primary_' + key: _spectrum(knots, values, 1. / reference, name)
                       for key, values in zip('rgb', curves)}
            import mitsuba as mi
            width = mi.MI_CIE_MAX - mi.MI_CIE_MIN
            if any(v and v * strength / reference < 1.17549435e-38 for curve in curves for v in curve):
                raise ConversionError(f'{name}: primary radiance underflows at unit drive.')
            if sum(map(max, curves)) * strength / reference * width > FLOAT_MAX:
                raise ConversionError(f'{name}: primary emission exceeds float32 spectral sample range.')
            spectrum = dict(type='blender_rgb_radiance', color=drive, **spectra)
        else:
            preview = {'type': 'rgb', 'value': source}
            spectrum = _spectrum(knots, curves[0], strength / reference, name)
            if weight is not None:
                from .materials.layered_emission import facing_mask
                preview = facing_mask(preview, weight, mix == 2, bound=True)
                spectrum = facing_mask(spectrum, weight, mix == 2, bound=True)
        if (not emitter or emitter.get('type') != 'area' or emitter.get('twosided') is not True
                or emitter.get('radiance') != preview):
            raise ConversionError(f'{name}: expected the authored two-sided area emitter.')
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
            if emitter.get('radiance') != preview:
                raise ConversionError(f'{name}: measured mesh emission preview changed after conversion.')
            counts[name] += 1
            transform = tuple(map(tuple, shape['to_world'].matrix))
            shapes[ident] = (key, id(shape), mesh, transform, shape.get('visibility'), shape['bsdf']['id'])
            output[key] = {**shape, 'emitter': {**emitter, 'radiance': _copy_field(spectrum)}}
        missing = {name for name, _ in self.tables.values()} - counts.keys()
        if missing or pending or (self.shapes is not None and self.shapes != shapes):
            raise ConversionError(f'Measured mesh emission lost an exact placement. Missing materials: {sorted(missing)}.')
        self.shapes, self.counts = shapes, counts
        return output

    def placement_counts(self):
        if self.counts is None:
            raise ConversionError('Convert the scene before counting measured mesh emission.')
        return dict(self.counts)
