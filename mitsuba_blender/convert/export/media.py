"""Translate Cycles volume closures into Mitsuba medium coefficients.

Use constant coefficients or OpenVDB fields on a shared voxel lattice.
A scene-level conversion owns the medium transition. A standalone BSDF
converter cannot represent it.
"""

import json
import math
from collections.abc import Mapping
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from ._identity import material_id
from ._placement import material_scope
from ._phase import translate as translate_phase
from ._volume_grid import (Grid, Source, add_world, coefficient_channels,
                           coefficient_grids, emission_grid, lattice)

from .. import ConversionError
from ...compat import uses_nodes
from .materials import _resolve


def volume_socket(owner):
    if owner is None or not uses_nodes(owner):
        return None
    output = owner.node_tree.get_output_node('CYCLES')
    socket = output.inputs.get('Volume') if output else None
    return socket if socket is not None and socket.is_linked else None


def has_volume_boundary(owner):
    """Prepare opt-in MaterialX solids before grouping repeated shapes."""
    settings = getattr(getattr(owner, 'original', owner), 'mitsuba', None)
    return (volume_socket(owner) is not None or
            bool(settings and settings.materialx_file and settings.materialx_units_per_meter))


def _constant(ctx, ref, name):
    socket = ref.node.inputs[name]
    value = _resolve.resolve(ctx, socket, stack=ref.stack)
    if not isinstance(value, _resolve.Constant):
        raise ConversionError(f'{ref.node.name}: volume {name!r} must be constant.')
    value = _resolve._convert(value.value, socket.type)
    if socket.type in {'RGBA', 'VECTOR'}:
        value = np.asarray(value[:3], dtype=np.float64)
    else:
        value = float(value)
    if not np.isfinite(value).all():
        raise ConversionError(f'{ref.node.name}: nonfinite {name!r}.')
    return value


def _phase(ctx, ref):
    phase = getattr(ref.node, 'phase', 'HENYEY_GREENSTEIN')
    return translate_phase(phase, lambda name: _constant(ctx, ref, name))


def _grid_attribute(socket, stack, vector):
    node, out, _ = _resolve.trace_source(socket, stack=stack)
    if node is None:
        return None
    if node.bl_idname == 'ShaderNodeVolumeInfo':
        if out.identifier in {'Density', 'Flame', 'Temperature'}:
            return out.identifier.lower(), False
        if vector and out.identifier == 'Color':
            return 'color', True
    if (node.bl_idname == 'ShaderNodeAttribute' and node.attribute_type == 'GEOMETRY'
            and node.attribute_name):
        if out.identifier == 'Fac':
            return node.attribute_name, False
        if vector and out.identifier in {'Vector', 'Color'}:
            return node.attribute_name, True
    return None


def _grid_term(ctx, ref, name):
    """Resolve a constant or a scalar/RGB field scaled by a constant."""
    socket = ref.node.inputs[name]
    vector = socket.type in {'RGBA', 'VECTOR'}
    unit = np.ones(3) if vector else 1.
    if socket.is_linked:
        field = _grid_attribute(socket, ref.stack, vector)
        if field:
            return *field, unit
        node, out, stack = _resolve.trace_source(socket, stack=ref.stack)
        scalar_math = (node and node.bl_idname == 'ShaderNodeMath'
                       and node.operation == 'MULTIPLY' and not node.use_clamp)
        vector_math = (vector and node and node.bl_idname == 'ShaderNodeVectorMath'
                       and node.operation in {'SCALE', 'MULTIPLY'} and out.identifier == 'Vector')
        if scalar_math or vector_math:
            for i in (0, 1):
                field = _grid_attribute(node.inputs[i], stack, vector_math)
                if field:
                    other = 'Scale' if node.operation == 'SCALE' else 1 - i
                    return *field, unit * _constant(ctx, _resolve.NodeRef(node, stack), other)
                if node.operation == 'SCALE':
                    break
    return '', False, _constant(ctx, ref, name)


def _grid_coefficients(ctx, ref, grid, factor):
    coeffs = []
    for name in ('Absorption Coefficients', 'Scatter Coefficients', 'Emission Coefficients'):
        attribute, rgb, color = _grid_term(ctx, ref, name)
        if np.any(color < 0.):
            raise ConversionError('Negative volume coefficients cannot be transported.')
        if color.any() and not attribute:
            raise ConversionError(f'OpenVDB {name} requires a spatially bounded field.')
        coeffs.append((attribute, rgb, color))
    (an, ar, a), (sn, sr, s), (en, er, e) = coeffs
    if e.any():
        grid.sources.append(Source(en, e * factor, rgb=er))
    grid.add(Source(an, a * factor, rgb=ar), Source(sn, s * factor, rgb=sr))
    return a, s


def _grid_light(ctx, ref, grid, factor, prefix):
    strength_attr, _, scale = _grid_term(ctx, ref, prefix + 'Strength')
    if not prefix and scale < 0.:
        raise ConversionError('Negative emission strength cannot be transported.')
    if scale > 0.:
        color_attr, rgb, color = _grid_term(ctx, ref, prefix + 'Color')
        if np.any(color < 0.):
            raise ConversionError('Negative volume emission coefficients cannot be transported.')
        if color.any():
            if color_attr and strength_attr:
                raise ConversionError('OpenVDB emission cannot multiply two spatial inputs.')
            name = strength_attr or color_attr
            if not name:
                raise ConversionError('OpenVDB emission needs a density grid or another attribute.')
            grid.sources.append(Source(name, color * (scale * factor), rgb=rgb))


def _grid_sources(ctx, ref, grid, factor):
    _grid_light(ctx, ref, grid, factor, 'Emission ')
    intensity = _constant(ctx, ref, 'Blackbody Intensity')
    if intensity <= 0.:
        return
    slot = ref.node.inputs.get('Temperature Attribute')
    if slot is None or slot.is_linked:
        raise ConversionError('OpenVDB blackbody emission needs a named temperature field.')
    tint = _constant(ctx, ref, 'Blackbody Tint')
    if np.any(tint < 0.):
        raise ConversionError('Expected a nonnegative Blackbody Tint.')
    if tint.any():
        linked, _, temperature = _grid_term(ctx, ref, 'Temperature')
        if linked:
            if slot.default_value:
                raise ConversionError('OpenVDB temperature cannot multiply two fields.')
            node, _, _ = _resolve.trace_source(ref.node.inputs['Temperature'], stack=ref.stack)
            if (node.bl_idname == 'ShaderNodeMath'
                    and sum(s.is_linked for s in node.inputs) != 1):
                raise ConversionError('Linked temperature can only be scaled by an unlinked value.')
            grid.linked_temperatures.add(linked)
        name = linked or slot.default_value
        if not name:
            raise ConversionError('OpenVDB blackbody emission needs a named temperature field.')
        grid.sources.append(Source(name, tint * factor, max(0., temperature), intensity))


def _blackbody(ctx, ref):
    intensity = _constant(ctx, ref, 'Blackbody Intensity')
    if intensity <= 0.:
        return np.zeros(3)
    attribute = ref.node.inputs.get('Temperature Attribute')
    if attribute and (attribute.is_linked or attribute.default_value not in ('', 'temperature')):
        raise ConversionError('Blackbody emission with a temperature field requires spatial evaluation.')
    from .blackbody import scene_linear
    t = max(0., _constant(ctx, ref, 'Temperature'))
    # Cycles svm_node_principled_volume uses micrometre radiometric units
    # and linearly interpolates between 1 and T^4 before multiplying tint.
    scale = 5.670373e-14 / math.pi * (1. + intensity * (t ** 4 - 1.))
    tint = _constant(ctx, ref, 'Blackbody Tint')
    if np.any(tint < 0.):
        raise ConversionError('Expected a nonnegative Blackbody Tint.')
    return max(0., scale) * tint * scene_linear(t, clamp=False)


def _coefficient_terms(ctx, socket, stack, factor, grid, phase_leaves=None):
    if not factor:
        return
    node, _, group = _resolve.trace_source(socket, stack=stack)
    if node is None:
        return
    ref = _resolve.NodeRef(node, group)
    kind = node.bl_idname
    if kind in {'ShaderNodeAddShader', 'ShaderNodeMixShader'}:
        if kind == 'ShaderNodeMixShader':
            f = min(1., max(0., _constant(ctx, ref, 'Fac')))
            weights = (1. - f, f)
        else:
            weights = (1., 1.)
        for branch, w in zip(list(node.inputs)[-2:], weights):
            yield from _coefficient_terms(ctx, branch, group, factor * w, grid, phase_leaves)
        return

    def read(name):
        return _constant(ctx, ref, name)

    # Match Cycles kernel/svm/closure.h. The absorption-only node uses the
    # complement of the UI color. The scatter-only node has unit albedo.
    e = np.zeros(3)
    thermal = np.zeros(3)
    if kind == 'ShaderNodeEmission':
        a, s = np.zeros(3), np.zeros(3)
        if grid:
            _grid_light(ctx, ref, grid, factor, '')
        else:
            e = read('Strength') * read('Color')
    elif kind == 'ShaderNodeVolumeCoefficients':
        if grid:
            a, s = _grid_coefficients(ctx, ref, grid, factor)
        else:
            e = read('Emission Coefficients')
            a = read('Absorption Coefficients')
            s = read('Scatter Coefficients')
    elif kind in {'ShaderNodeVolumeAbsorption', 'ShaderNodeVolumeScatter',
                  'ShaderNodeVolumePrincipled'}:
        density_input, density_rgb = '', False
        if grid:
            density_input, _, strength = _grid_term(ctx, ref, 'Density')
            density = max(0., strength)
        else:
            density = max(0., read('Density'))
        color_field = ''
        if grid and kind == 'ShaderNodeVolumePrincipled':
            color_field, rgb, color = _grid_term(ctx, ref, 'Color')
            if color_field and not rgb:
                raise ConversionError('Linked OpenVDB albedo requires an RGB field.')
        elif grid and kind == 'ShaderNodeVolumeScatter':
            # A pure scatter closure has sigma_s = sigma_t = Color * Density.
            # Either factor can supply the field when the other is constant.
            color_field, rgb, color = _grid_term(ctx, ref, 'Color')
            if color_field and density:
                if density_input:
                    raise ConversionError('OpenVDB scattering cannot multiply two fields.')
                density_input, density_rgb = color_field, rgb
        else:
            color = read('Color')
        if kind == 'ShaderNodeVolumeAbsorption':
            a, s = (1. - color) * density, np.zeros(3)
        elif kind == 'ShaderNodeVolumeScatter':
            a, s = np.zeros(3), color * density
        else:
            if grid:
                _grid_sources(ctx, ref, grid, factor)
            else:
                strength = max(0., read('Emission Strength'))
                if strength:
                    e = read('Emission Color') * strength
                # Only the fitted blackbody can have negative components.
                thermal = _blackbody(ctx, ref)
            absorb = np.sqrt(np.maximum(0., read('Absorption Color')))
            for name in ('Color Attribute', 'Density Attribute'):
                slot = node.inputs.get(name)
                if slot is None:
                    continue
                attr = slot.default_value
                if slot.is_linked or (not grid and name == 'Color Attribute' and attr):
                    raise ConversionError(f'Unsupported volume attribute {name!r}.')
                if grid and name == 'Color Attribute' and color_field:
                    if attr:
                        raise ConversionError('OpenVDB color cannot multiply two fields.')
                    attr = color_field
                if grid and density and name == 'Color Attribute' and attr:
                    # With black absorption color, sigma_t = density and
                    # sigma_s = density * filtered albedo. The two Cycles
                    # attribute lookups draw independent stochastic taps.
                    if absorb.any() or np.any(color > 1.):
                        raise ConversionError('OpenVDB albedo needs black Absorption Color and Color <= 1.')
                    grid.color = attr
                if name == 'Density Attribute':
                    if grid and density:
                        if density_input and attr:
                            raise ConversionError('OpenVDB density cannot multiply two fields.')
                        density_input = attr or density_input
                    if not grid and attr not in ('', 'density'):
                        raise ConversionError(f'Unknown volume density attribute {attr!r}.')
            a = np.maximum(1. - color, 0.) * np.maximum(1. - absorb, 0.) * density
            s = color * density
        if grid and density:
            if not density_input:
                raise ConversionError('OpenVDB requires one named density attribute.')
            grid.add(Source(density_input, a * factor, rgb=density_rgb),
                     Source(density_input, s * factor, rgb=density_rgb))
    else:
        raise ConversionError(f'Unsupported volume closure {kind!r}.')
    if np.any(a < 0.) or np.any(s < 0.) or np.any(e < 0.):
        raise ConversionError('Negative volume coefficients cannot be transported.')
    if phase_leaves is not None:
        phase_leaves.append(node.phase if kind == 'ShaderNodeVolumeScatter' else None)
    yield a * factor, s * factor, (e + thermal) * factor, _phase(ctx, ref) if s.any() else None


def _transport_terms(ctx, socket, grid=None, *, cycles_rgb_phase_mean=False):
    absorption = np.zeros(3)
    scattering = np.zeros(3)
    phase = None
    emission = np.zeros(3)
    phase_leaves = [] if cycles_rgb_phase_mean else None
    terms = _coefficient_terms(ctx, socket, (), 1., grid, phase_leaves)
    if phase_leaves is not None:
        terms = list(terms)
        cycles_rgb_phase_mean = (
            len(terms) == 2 and set(phase_leaves) == {'RAYLEIGH', 'HENYEY_GREENSTEIN'}
            and {p['type'] for _, _, _, p in terms if p} == {'rayleigh', 'hg'}
            and all(not a.any() and not e.any() and np.isfinite(s).all() and (s > 0.).all()
                    for a, s, e, _ in terms)
        )
    for a, s, e, p in terms:
        if p is not None:
            if grid and phase is not None and phase != p:
                # A common spatial multiplier cancels from every ratio.
                # Interpolating a grid of per-voxel ratios is not equivalent.
                fields = {(t.attribute, t.rgb) for t in grid.scattering}
                if len(fields) != 1:
                    raise ConversionError('Mixed OpenVDB closures require spatial phase weights.')
            phase = _combined_phase(phase, scattering, p, s, cycles_rgb_phase_mean=cycles_rgb_phase_mean)
        absorption += a
        scattering += s
        emission += e
    if grid:
        if grid.color and grid.closures > 1:
            raise ConversionError('Spatial OpenVDB albedo requires a single extinction closure.')
        try:
            grid.check_temperatures()
        except ValueError as e:
            raise ConversionError(str(e)) from e
        grid.share_density()
    if emission.any() or (grid and grid.sources):
        import mitsuba as mi
        if not hasattr(mi.Medium, 'has_emission'):
            raise ConversionError('Volume emission requires the paired renderer with emitting media.')
        if 'rgb' not in mi.variant():
            raise ConversionError('The Cycles emission coefficients require RGB transport.')
        if not np.isfinite(emission).all() or np.abs(emission).max() > np.finfo(np.float32).max:
            raise ConversionError('Volume emission exceeds the supported radiance range.')
    return absorption, scattering, phase, emission


def _extinction(absorption, scattering):
    sigma_t = absorption + scattering
    if (np.any(absorption < 0.) or np.any(scattering < 0.) or not np.isfinite(sigma_t).all()
            or sigma_t.max() > np.finfo(np.float32).max):
        raise ConversionError('Volume coefficients must be finite and nonnegative.')
    albedo = np.divide(scattering, sigma_t, out=np.zeros(3), where=sigma_t > 0.)
    return sigma_t, albedo


def _spectrum(ctx, color):
    if np.all(color == color[0]):
        return float(color[0])
    return ctx.spectrum(color.tolist())


def homogeneous(ctx, socket, *, infinite=False):
    surface = socket.node.inputs.get('Surface')
    mean_phase = (getattr(ctx, 'cycles_rgb_phase_mean', False) and not infinite and ctx.world_terms is None
                  and (surface is None or not surface.is_linked))
    return homogeneous_parameters(
        ctx, *_transport_terms(ctx, socket, cycles_rgb_phase_mean=mean_phase), infinite=infinite)


def _combined_phase(phase, scattering, other, extra, *, cycles_rgb_phase_mean=False):
    """Use the existing common ratio or the explicitly enabled Cycles compatibility rule."""
    if not extra.any():
        return phase
    if not scattering.any():
        return other
    phase = phase or {'type': 'isotropic'}
    other = other or {'type': 'isotropic'}
    if phase == other:
        return phase
    total = scattering + extra
    active = total > 0.
    weight = extra[active] / total[active]
    ratio = float(weight[0])
    if (not 0. < np.float32(ratio) < 1. or
            not np.allclose(weight, ratio, rtol=2e-6, atol=0.) or
            not np.allclose(1. - weight, 1. - ratio, rtol=2e-6, atol=0.)):
        if not cycles_rgb_phase_mean:
            raise ConversionError('These volume phase functions require RGB-dependent weights.')
        # Cycles closure_sample_weight uses average(RGB); phase evaluation
        # and sampling normalize these two weights after summing extinction.
        with np.errstate(over='ignore', invalid='ignore'):
            sample_weights = np.asarray((scattering, extra), dtype=np.float32).sum(axis=1)
            sample_weights *= np.float32(1. / 3.)
            combined = sample_weights[0] + sample_weights[1]
        if not np.isfinite(combined) or not (sample_weights > 0.).all():
            raise ConversionError('Invalid Cycles RGB phase sample weights.')
        ratio = float(sample_weights[1] / combined)
        if not 0. < ratio < 1.:
            raise ConversionError('Unrepresentable Cycles RGB phase sample ratio.')
    return {'type': 'blendphase', 'weight': ratio, 'phase1': phase, 'phase2': other}


def homogeneous_parameters(ctx, absorption, scattering, phase, emission, *, infinite=False):
    """Combine per-distance coefficients before computing single-scattering albedo.

    Cycles keeps the world entry on its volume stack inside each object.
    Mitsuba instead selects the boundary's interior as the one current medium.
    """
    sigma_t, albedo = _extinction(absorption, scattering)
    if not sigma_t.any() and not emission.any():
        return None
    if infinite:
        if np.any((absorption == 0.) & (emission != 0.)):
            raise ConversionError('World emission needs absorptive extinction in every emitting channel.')
        ctx.world_terms = absorption, scattering, phase, emission
    elif ctx.world_terms is not None:
        wa, ws, wp, we = ctx.world_terms
        phase = _combined_phase(phase, scattering, wp, ws)
        sigma_t, albedo = _extinction(absorption + wa, scattering + ws)
        emission = emission + we
    if not np.isfinite(emission).all() or np.abs(emission).max() > np.finfo(np.float32).max:
        raise ConversionError('Volume emission exceeds the supported radiance range.')
    scale = float(sigma_t.max()) or 1.
    params = {'type': 'homogeneous', 'scale': scale,
              'sigma_t': _spectrum(ctx, sigma_t / scale),
              'albedo': _spectrum(ctx, albedo)}
    if emission.any():
        params['emission_scale'] = float(np.abs(emission).max())
        params['emission'] = _spectrum(ctx, emission / params['emission_scale'])
    if phase:
        params['phase'] = phase
    return params


def _prepare_measured_media(ctx, layer, materials, units_per_meter, spectral_output):
    if materials is None:
        return {}
    if not isinstance(materials, Mapping):
        raise ConversionError('Measured media require a mapping keyed by exact original Material datablocks.')
    if not materials:
        return {}
    import bpy
    import mitsuba as mi

    if not spectral_output or mi.variant() not in {'cuda_ad_rgb', 'cuda_ad_spectral'}:
        raise ConversionError('Measured media require opt-in spectral export with a CUDA RGB or spectral variant.')
    if not ctx.use_volumes or ctx.nested_absorption is not None:
        raise ConversionError('Measured media require View Layer volumes and disjoint boundaries.')
    if layer.material_override is not None:
        raise ConversionError('A View Layer material override makes measured material selection ambiguous.')
    integrator = ctx.medium_integrator
    if integrator.get('type') != 'volpathmis' or not integrator.get('use_spectral_mis', True):
        raise ConversionError('Measured media require volpathmis with spectral MIS enabled.')
    if (not isinstance(units_per_meter, (int, float))
            or not math.isfinite(units_per_meter) or units_per_meter <= 0.):
        raise ConversionError('Measured media require a finite positive number of scene units per metre.')
    try:
        from mitsuba.python.spectral_volume import measured_scattering_medium
    except ImportError as error:
        raise ConversionError('Measured media require the paired spectral renderer.') from error

    result = {}
    for owner, values in materials.items():
        if not isinstance(owner, bpy.types.Material) or owner.is_evaluated:
            raise ConversionError('Measured media require exact original Material datablock keys.')
        uid = owner.session_uid
        if uid in result:
            raise ConversionError(f'{owner.name_full}: ambiguous measured material identity.')
        socket = volume_socket(owner)
        settings = getattr(owner, 'mitsuba', None)
        if (socket is None or len(socket.links) != 1 or
                (settings and (settings.materialx_file or settings.use_materialx_opaque_film))):
            raise ConversionError(f'{owner.name_full}: measured media require a native Volume Coefficients shader.')
        node = socket.links[0].from_node
        if (node.bl_idname != 'ShaderNodeVolumeCoefficients' or node.phase != 'HENYEY_GREENSTEIN'
                or any(port.is_linked for port in node.inputs)
                or any(socket.node.inputs[name].is_linked for name in ('Surface', 'Displacement'))
                or any(node.inputs['Emission Coefficients'].default_value)):
            raise ConversionError(f'{owner.name_full}: measured media require a direct constant '
                                  'volume-only HG Volume Coefficients shader without emission.')
        required = {'wavelengths_nm', 'sigma_s', 'sigma_t'}
        if (not isinstance(values, Mapping) or not required <= values.keys()
                or values.keys() - (required | {'g'})):
            raise ConversionError(f'{owner.name_full}: measured media require wavelengths_nm, '
                                  'sigma_s, sigma_t and optional g.')
        try:
            params = measured_scattering_medium(
                values['wavelengths_nm'],
                np.asarray(values['sigma_s'], dtype=float) / units_per_meter,
                np.asarray(values['sigma_t'], dtype=float) / units_per_meter,
                values.get('g', 0.))
        except (TypeError, ValueError) as error:
            raise ConversionError(f'{owner.name_full}: invalid measured coefficients: {error}') from error
        result[uid] = owner.name_full, params
    return result


def begin(ctx, integrator, scene, layer, *, nested_absorption=False, cycles_rgb_phase_mean=False,
          measured_media=None, scene_units_per_meter=None, spectral_output=False):
    """Keep per-scene state out of node conversion and reset it on reuse."""
    ctx.medium_integrator = integrator
    ctx.volume_materials = {}
    ctx.volume_bounds = []
    ctx.camera_volumes = []
    ctx.world_medium = None
    ctx.world_terms = None
    ctx.use_volumes = getattr(layer, 'use_volumes', True)
    ctx.volume_scene = scene
    ctx.volumes_enabled = False
    ctx.nested_absorption = None
    ctx.cycles_rgb_phase_mean = False
    if cycles_rgb_phase_mean and ctx.use_volumes:
        import mitsuba as mi

        ctx.cycles_rgb_phase_mean = (
            scene.render.engine == 'CYCLES'
            and mi.variant() in {'scalar_rgb', 'cuda_ad_rgb'}
            and not getattr(scene.cycles, 'volume_biased', False)
        )
    if nested_absorption and ctx.use_volumes:
        import mitsuba as mi
        from ._nested_absorption import NestedAbsorption

        if (scene.render.engine != 'CYCLES' or scene.render.use_motion_blur or
                'rgb' not in (mi.variant() or '')):
            raise ConversionError('Nested absorption requires an RGB Cycles export without motion blur.')
        if scene.cycles.pixel_filter_type != 'BOX' or getattr(scene.cycles, 'volume_biased', False):
            raise ConversionError('Nested absorption requires a box camera filter and unbiased volume transport.')
        ctx.nested_absorption = NestedAbsorption()
    ctx.measured_media = _prepare_measured_media(
        ctx, layer, measured_media, scene_units_per_meter, spectral_output)
    ctx.unbound_measured_media = set(ctx.measured_media)


def finish(ctx):
    if getattr(ctx, 'unbound_measured_media', None):
        names = sorted(ctx.measured_media[uid][0] for uid in ctx.unbound_measured_media)
        raise ConversionError(f'Measured materials were not exported: {", ".join(names)}.')
    if ctx.nested_absorption is not None and ctx.nested_absorption.boundaries:
        def store_absorption(absorption):
            zeros = np.zeros(3)
            return _store(ctx, homogeneous_parameters(ctx, absorption, zeros, None, zeros))

        ctx.nested_absorption.finalize(ctx.world_medium, store_absorption)


def _enable(ctx):
    if ctx.volumes_enabled:
        return
    from .integrator import _paths
    integrator = ctx.medium_integrator
    render = ctx.volume_scene.render
    if integrator.get('type') in {'volpath', 'volpathmis'}:
        ctx.volumes_enabled = True
        return
    paths = _paths(integrator)
    if not paths:
        raise ConversionError(
            f"Integrator {integrator.get('type')!r} cannot transport the exported volumes.")
    if render.engine == 'MITSUBA' and ctx.volume_scene.mitsuba.custom_integrator.strip():
        raise ConversionError('A custom integrator with media must explicitly use volpath or volpathmis.')
    for path in paths:
        path['type'] = 'volpath'
        if render.engine == 'CYCLES' or getattr(getattr(ctx.volume_scene, 'mitsuba', None),
                                                 'use_cycles_path', False):
            path['cycles_lobe_limits'] = True
            path['volume_max_depth'] = ctx.volume_scene.cycles.volume_bounces
    ctx.log('Volume closures require volumetric transport. Using volpath.', 'INFO')
    ctx.volumes_enabled = True


def _store(ctx, medium):
    _enable(ctx)
    name = f'hsr-medium-{ctx.counter}'
    ctx.data_add(medium, name)
    return ctx.create_ref(name)


def world(ctx, owner):
    socket = volume_socket(owner)
    if socket is not None and ctx.use_volumes:
        if getattr(ctx, 'measured_media', None):
            raise ConversionError('A world volume cannot be combined with measured media.')
        if ctx.nested_absorption is None:
            params = homogeneous(ctx, socket, infinite=True)
        else:
            terms = _transport_terms(ctx, socket)
            ctx.nested_absorption.absorption(terms)
            params = homogeneous_parameters(ctx, *terms, infinite=True)
        if params is not None:
            ctx.world_medium = _store(ctx, params)


def material(ctx, owner):
    """Called by the shape exporter before it asks for the surface BSDF."""
    socket = volume_socket(owner)
    if socket is None:
        return
    key = material_id(owner, ctx)
    if key in ctx.volume_materials:
        return
    if getattr(ctx, 'measured_media', None):
        uid = owner.original.session_uid
        if uid in ctx.measured_media:
            _, params = ctx.measured_media[uid]
            ctx.volume_materials[key] = _store(ctx, params) if params is not None else None
            ctx.unbound_measured_media.discard(uid)
            return
    params = None
    if ctx.use_volumes:
        with material_scope(ctx, owner):
            if ctx.nested_absorption is None:
                params = homogeneous(ctx, socket)
            else:
                surface = socket.node.inputs.get('Surface')
                if surface is not None and surface.is_linked:
                    raise ConversionError('Nested absorption requires volume-only boundary materials.')
                absorption = ctx.nested_absorption.absorption(_transport_terms(ctx, socket))
                if absorption.any():
                    ctx.nested_absorption.materials[key] = absorption
    ctx.volume_materials[key] = _store(ctx, params) if params is not None else None


def materialx_interior(ctx, owner, params):
    """Use the same checked medium lifecycle as native Blender volumes."""
    if not hasattr(ctx, 'medium_integrator'):
        raise ConversionError('MaterialX interior requires scene-level medium export.')
    key = material_id(owner, ctx)
    if key in ctx.volume_materials or volume_socket(owner) is not None:
        raise ConversionError('A MaterialX interior conflicts with the Blender Volume connection.')
    if ctx.use_volumes:
        if ctx.nested_absorption is not None:
            raise ConversionError('Nested absorption does not support MaterialX interiors.')
        if ctx.world_medium is not None:
            raise ConversionError('A MaterialX interior and world volume need combined '
                                  'extinction, scattering and emission coefficients.')
        ctx.volume_materials[key] = _store(ctx, params)
    else:
        ctx.log(f'View Layer volumes are disabled. Omitting the interior of "{owner.name}".', 'INFO')
        ctx.volume_materials[key] = None


def check_visibility(obj, *, visible_shadow=None):
    flags = ('camera', 'diffuse', 'glossy', 'transmission', 'volume_scatter')
    if visible_shadow is None:
        visible_shadow = getattr(obj, 'visible_shadow', True)
    if not visible_shadow or not all(getattr(obj, 'visible_' + flag, True) for flag in flags):
        raise ConversionError(f'{obj.name}: selective volume boundary visibility is unsupported.')


def _register(ctx, bm, name, interior):
    # Mitsuba keeps one current medium per path. Blindly installing two
    # intersecting media loses the first one on exit from the second.
    points = np.array([v.co[:] for v in bm.verts])
    lo, hi = points.min(axis=0), points.max(axis=0)
    for other, a, b in ctx.volume_bounds:
        if np.all(hi >= a) and np.all(lo <= b):
            raise ConversionError(f'{name}: possible overlap with volume {other!r}. '
                                  'Export requires disjoint boundary bounds.')
    ctx.volume_bounds.append((name, lo, hi))
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    direction = Vector((0.7251, -0.0947, 0.6821)).normalized()
    for params, position, margin, animated in ctx.camera_volumes:
        if animated:
            raise ConversionError('An animated camera requires a medium check over the shutter.')
        if np.any(position < lo - margin) or np.any(position > hi + margin):
            continue
        distance = tree.find_nearest(Vector(position))[3]
        if distance is None or distance <= margin:
            raise ConversionError(f'{name}: volume may cross the aperture or near plane.')
        _, normal, _, _ = tree.ray_cast(Vector(position), direction)
        if normal is not None and normal.dot(direction) > 0:
            params['medium'] = interior.copy()


def check_boundary(ctx, mesh, parts, matrix, displacements):
    """Mitsuba allows one interior medium per closed, oriented boundary."""
    keys = [p[1] for p in parts]
    nested = getattr(ctx, 'nested_absorption', None)
    if nested is not None and any(k in nested.materials for k in keys):
        if len(parts) != 1 or parts[0][2] is not None or parts[0][3] != 'all':
            raise ConversionError(f'{mesh.name}: nested absorption requires one fully visible volume-only part.')
        if any(d is not None for d in displacements.values()):
            raise ConversionError(f'{mesh.name}: displaced medium boundaries are unsupported.')
        return
    interiors = [ctx.volume_materials.get(k) for k in keys]
    if not any(interiors):
        return
    if any(m != interiors[0] for m in interiors):
        raise ConversionError(f'{mesh.name}: different media on the same boundary.')
    if matrix is None or matrix.to_3x3().determinant() <= 0:
        raise ConversionError(f'{mesh.name}: volume boundary requires a positive static transform.')
    if any(d is not None for d in displacements.values()):
        raise ConversionError(f'{mesh.name}: displaced medium boundaries are unsupported.')
    # Reject open, non-manifold and inconsistently oriented edges. A reversed
    # solid also exchanges interior and exterior, even if all edges are paired.
    import bmesh
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not bm.faces or any(not e.is_manifold or not e.is_contiguous for e in bm.edges):
            raise ConversionError(f'{mesh.name}: volume boundary must be closed and consistently oriented.')
        if bm.calc_volume(signed=True) <= 0:
            raise ConversionError(f'{mesh.name}: volume boundary requires outward normals.')
        bm.transform(matrix)
        _register(ctx, bm, mesh.name, interiors[0])
    finally:
        bm.free()


def bind_boundary(ctx, entry, bsdf, mesh=None):
    nested = ctx.nested_absorption
    if nested is not None and bsdf in nested.materials:
        nested.collect(nested.materials[bsdf], entry, mesh)
        return
    interior = ctx.volume_materials.get(bsdf)
    if interior is not None:
        entry['interior'] = interior.copy()
        if ctx.world_medium is not None:
            entry['exterior'] = ctx.world_medium.copy()


def sensor(ctx, params, instance):
    if ctx.world_medium is not None:
        params['medium'] = ctx.world_medium.copy()
    if ctx.nested_absorption is not None:
        ctx.nested_absorption.sensors.append(params)
        return
    camera = instance.object.data
    corners = camera.view_frame(scene=ctx.volume_scene)
    near = float(camera.clip_start)
    if camera.type == 'ORTHO':
        margin = max(math.hypot(c.x, c.y, near) for c in corners)
    else:
        margin = max(c.length * near / abs(c.z) for c in corners)
    margin += float(params.get('aperture_radius', 0.0))
    import mitsuba as mi
    animated = isinstance(params['to_world'], mi.AnimatedTransform4f)
    center = np.array(instance.matrix_world.translation[:])
    ctx.camera_volumes.append((params, center, margin, animated))


def _read_fields(data, modified, attributes, cubic, budget):
    """Read referenced grids once under the same evaluated VDB snapshot."""
    tool = os.environ.get('MI_VDB_DENSITY') or shutil.which('mi-vdb-density')
    if not tool:
        raise ConversionError('OpenVDB export requires mi-vdb-density on PATH or MI_VDB_DENSITY.')
    if not data.grids.is_loaded and not data.grids.load():
        raise ConversionError(f'{data.name}: loading volume failed: {data.grids.error_message}')
    result, descriptions, commands = {}, {}, {}
    settings = getattr(data, 'render', None)
    precision = getattr(settings, 'precision', 'FULL')
    clipping = float(getattr(settings, 'clipping', 0.))
    with tempfile.TemporaryDirectory(prefix='mitsuba-vdb-') as directory:
        source = data.grids.frame_filepath
        if modified or data.packed_file or not source:
            # Evaluated grids may differ from the file on disk.
            source = str(Path(directory) / 'evaluated.vdb')
            if not data.grids.save(filepath=source):
                raise ConversionError(f'{data.name}: could not save evaluated volume.')
        raw = Path(directory) / 'samples.f32'

        def source_stamp():
            try:
                stat = os.stat(source)
            except OSError as e:
                raise ConversionError(f'{data.name}: cannot stat the OpenVDB source: {e}') from e
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        stamp = source_stamp()

        def read(attribute, *args):
            try:
                run = subprocess.run(commands[attribute] + list(args), check=True,
                                     text=True, capture_output=True)
            except subprocess.CalledProcessError as e:
                raise ConversionError(
                    f'{data.name}: OpenVDB {attribute!r} import failed: {e.stderr.strip()}') from e
            except OSError as e:
                raise ConversionError(f'Cannot start OpenVDB reader: {e}') from e
            return json.loads(run.stdout)

        for attribute, channels in attributes.items():
            if data.grids.get(attribute) is None:
                raise ConversionError(f'{data.name}: missing volume attribute {attribute!r}.')
            command = [tool, source, attribute, str(raw), str(budget),
                       '--precision', precision, '--clipping', str(clipping)]
            if channels == 3:
                command.append('--rgb')
            commands[attribute] = command
            descriptions[attribute] = read(attribute, '--describe')

        unit, shape, windows = lattice(descriptions, cubic, budget)
        for attribute, window in windows.items():
            channels = attributes[attribute]
            meta = read(attribute, '--window', *map(str, window))
            active = descriptions[attribute]['active_index_xyz']
            expected_active = None if active is None else (np.asarray(active) - window[:3]).tolist()
            if meta['active_xyz'] != expected_active:
                raise ConversionError(f'{data.name}: OpenVDB {attribute!r} topology changed during export.')
            if tuple(meta['shape_zyx']) != shape or raw.stat().st_size != 4 * channels * math.prod(shape):
                raise ConversionError(f'{data.name}: invalid VDB dimensions {meta["shape_zyx"]!r}.')
            result[attribute] = np.fromfile(raw, dtype=np.float32).reshape((*shape, channels)), unit
        if source_stamp() != stamp:
            raise ConversionError(f'{data.name}: OpenVDB source changed during export.')
    return unit, shape, result


def _grid_material(ctx, obj):
    slots = obj.material_slots
    mat = ctx.material_override or (slots[0].material if slots else None)
    if mat is None:
        # Cycles' default_volume is an unmodified PrincipledVolumeNode.
        return Grid('density'), np.ones(3), np.full(3, 0.5), None
    interpolation = getattr(getattr(mat, 'cycles', None), 'volume_interpolation', 'LINEAR')
    if interpolation not in ('LINEAR', 'CUBIC'):
        raise ConversionError(f'{mat.name}: unsupported volume interpolation {interpolation!r}.')
    output = mat.node_tree.get_output_node('CYCLES') if uses_nodes(mat) else None
    if output and output.inputs['Surface'].is_linked:
        raise ConversionError(f'{mat.name}: OpenVDB with a surface closure is unsupported.')
    socket = volume_socket(mat)
    if socket is None:
        return None
    # Cycles' interpolation property can change without tagging the material
    # ID. A viewport graph can then silently retain the previous filter.
    original_cycles = getattr(mat.original, 'cycles', None)
    original_interpolation = getattr(original_cycles, 'volume_interpolation', interpolation)
    if ctx.deg.mode == 'VIEWPORT' and original_interpolation != interpolation:
        raise ConversionError(f'{mat.name}: OpenVDB volume interpolation differs from the '
                              'viewport material. Refresh the material or export the render '
                              'dependency graph.')
    grid = Grid('', cubic=interpolation == 'CUBIC')
    absorption, scattering, phase, emission = _transport_terms(ctx, socket, grid)
    sigma_t, albedo = _extinction(absorption, scattering)
    if emission.any():
        raise ConversionError(f'{mat.name}: OpenVDB requires spatially bounded emission.')
    return grid, sigma_t, albedo, phase


def _volume_fields(obj, grid, sigma_t, albedo, *, with_world=False):
    # Bound both the raw fields and the padded output on the union of
    # all active regions. Reject disparate transforms before allocating.
    scale = float(sigma_t.max())
    color = grid.density_rgb or not np.all(sigma_t == sigma_t[0])
    attributes = grid.attributes(scale)
    channels = (sum(map(coefficient_channels, grid.coefficients))
                if grid.coefficients else (3 if color else 1) + 3 * bool(grid.color))
    if with_world:
        # World extinction can turn even a scalar density into two RGB grids.
        channels = 6
    channels += 3 * bool(grid.sources)
    budget = (64 * 1024 ** 2) // max(channels, sum(attributes.values()))
    unit, shape, fields = _read_fields(obj.data, bool(obj.modifiers), attributes, grid.cubic, budget)
    if unit is None:
        # Clipping can remove the entire topology of all requested fields.
        return None, {}, 0., None, 0.
    regions = dict.fromkeys(fields, np.s_[:, :, :])
    fit = matrix = None
    if any(s.blackbody for s in grid.sources):
        from mathutils import Color
        from mitsuba.python.plugins.textures import blender_color as fit
        matrix = np.asarray([Color(x).from_rec709_linear_to_scene_linear() for x in np.eye(3)]).T
    emission, peak = emission_grid(grid.sources, fields, shape, regions, fit, matrix)
    if grid.coefficients:
        grids, scale = coefficient_grids(grid.coefficients, fields, shape, regions)
        return Matrix(unit), grids, scale, emission, peak
    if grid.color:
        values = fields[grid.color][0]
        values *= np.asarray(albedo, dtype=np.float32)
        if values.max(initial=0.) > 1.:
            raise ValueError('OpenVDB scattering albedo exceeds one.')
        # Density normalization also works in place and may share this field.
        albedo = values.copy()
    if scale:
        values = fields[grid.density][0]
        maximum = float(values.max(initial=0.))
        if maximum:
            values /= maximum
        if color:
            values = values * np.asarray(sigma_t / scale, dtype=np.float32)
        scale *= maximum
        density = values
    else:
        # The extinction grid determines the tracking bounds even for a
        # transparent flame. The positive sampling floor supplies events.
        density = np.zeros((*shape, 1), dtype=np.float32)
    return Matrix(unit), {'sigma_t': density, 'albedo': albedo}, scale, emission, peak


def export_grid(ctx, instance):
    """Attach a voxel medium to the exact affine support of all active fields."""
    import bmesh
    import mitsuba as mi
    obj = instance.object
    if ctx.nested_absorption is not None:
        raise ConversionError('Nested absorption does not support OpenVDB boundaries.')
    if ctx.motion is not None:
        raise ConversionError(f'{obj.name}: OpenVDB motion over a shutter is unsupported.')
    check_visibility(obj)
    material_spec = _grid_material(ctx, obj)
    if material_spec is None:
        return
    grid, sigma_t, albedo, phase = material_spec
    if not sigma_t.any() and not grid.sources:
        return
    # Cycles' optional biased integrator samples along the ray at a finite
    # step size. Tracking the continuous density can give a different image
    # at coarse steps, even with exactly the same grid and transform.
    scene = ctx.volume_scene
    cycles = scene.render.engine == 'CYCLES' or (
        scene.render.engine == 'MITSUBA' and scene.mitsuba.use_cycles_path
        and not scene.mitsuba.custom_integrator.strip())
    if cycles and getattr(scene.cycles, 'volume_biased', False):
        raise ConversionError(
            f'{obj.name}: biased Cycles volume ray marching is unsupported for OpenVDB grids.')
    with_world = ctx.world_terms is not None
    if (grid.coefficients or with_world) and 'rgb' not in mi.variant():
        raise ConversionError('Independent coefficient fields require RGB transport.')
    if (grid.color or grid.density_rgb or not np.all(sigma_t == sigma_t[0])) and 'spectral' in mi.variant():
        raise ConversionError('Spectral extinction requires a physical spectral density model.')
    try:
        with np.errstate(over='raise', invalid='raise'):
            unit, grids, scale, emission, peak = _volume_fields(
                obj, grid, sigma_t, albedo, with_world=with_world)
    except (FloatingPointError, ValueError) as e:
        raise ConversionError(f'{obj.name}: invalid OpenVDB fields: {e}') from e
    if not scale and not peak:
        return

    # Flip all fields together for reflections so the boundary remains outward.
    transform = instance.matrix_world @ unit
    reverse = transform.to_3x3().determinant() < 0
    if reverse:
        transform = (transform @ Matrix.Translation((1., 0., 0.))
                     @ Matrix.Diagonal((-1., 1., 1., 1.)))
    if not transform.to_3x3().determinant() > 0:
        raise ConversionError(f'{obj.name}: singular density transform.')
    if obj.data.render.space == 'OBJECT':
        # Cycles scene/object.cpp::object_volume_density applies the
        # same correction to extinction and emission, independently.
        diagonal = Vector((1., 1., 1.)).normalized()
        distance = (instance.matrix_world.to_3x3() @ diagonal).length
        scale /= distance
        peak /= distance
    if max(scale, peak) > np.finfo(np.float32).max:
        raise ConversionError(f'{obj.name}: invalid volume coefficient scale.')

    if with_world:
        wa, ws, wp, we = ctx.world_terms
        try:
            with np.errstate(over='raise', invalid='raise'):
                grids, scale, emission, peak, local_scatter = add_world(
                    grids, scale, emission, peak, wa, ws, we)
        except (FloatingPointError, ValueError) as e:
            raise ConversionError(f'{obj.name}: invalid OpenVDB world combination: {e}') from e
        if ws.any():
            if local_scatter and (phase or {'type': 'isotropic'}) != wp:
                raise ConversionError(f'{obj.name}: OpenVDB needs spatial phase weights for this world.')
            phase = wp

    def write(label, values):
        filename = Path('volumes') / f'{label}-{ctx.counter}.vol'
        path = Path(ctx.directory) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if reverse:
            values = np.ascontiguousarray(values[:, :, ::-1, :])
        mi.VolumeGrid(values).write(str(path))
        return {'type': 'gridvolume', 'filename': filename.as_posix(),
                'to_world': ctx.transform_matrix(transform),
                'filter_type': 'tricubic' if grid.cubic else 'trilinear',
                'wrap_mode': 'clamp', 'raw': values.shape[-1] == 3, 'accel': False}

    # Cycles scene/volume.cpp places the boundary at the centers of the
    # first and last padded voxels. The texture still spans whole texels.
    size = next(iter(grids.values())).shape[2::-1]
    half = tuple(.5 - .5 / n for n in size)
    cube = transform @ Matrix.Translation((.5, .5, .5)) @ Matrix.Diagonal((*half, 1.))
    medium = {'type': 'heterogeneous', 'scale': scale}
    for field, values in grids.items():
        label = 'density' if field == 'sigma_t' else field
        medium[field] = _spectrum(ctx, values) if values.ndim == 1 else write(label, values)
    if grid.cubic or with_world:
        # The positive B-spline weights sum to one. Leave a rounding margin.
        medium['majorant_factor'] = 1.00001
    if emission is not None:
        # A constvolume accepts unbounded RGB. A direct RGB parameter
        # on the heterogeneous plugin would reject signed thermal colors.
        medium['emission'] = ({'type': 'constvolume', 'value': _spectrum(ctx, emission)}
                              if emission.ndim == 1 else write('emission', emission))
        medium['emission_scale'] = peak
        extent = max(transform.to_3x3().col[i].length for i in range(3))
        medium['emission_sampling_rate'] = 2. / extent
    if phase:
        medium['phase'] = phase
    ref = _store(ctx, medium)
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=2., matrix=cube)
        _register(ctx, bm, obj.name, ref)
    finally:
        bm.free()
    entry = {'type': 'cube', 'to_world': ctx.transform_matrix(cube),
             'bsdf': {'type': 'null'}, 'interior': ref}
    if ctx.world_medium is not None:
        entry['exterior'] = ctx.world_medium.copy()
    ctx.data_add(entry)
