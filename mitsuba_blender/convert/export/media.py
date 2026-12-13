"""Translate Cycles volume closures into Mitsuba medium coefficients.

The graph is evaluated only for spatially constant inputs, or one external
density grid multiplied by constant coefficients. A scene-level conversion
owns the medium transition. A standalone BSDF converter cannot represent it.
"""

import json
import math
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


def _density_source(socket, stack, grid):
    node, out, _ = _resolve.trace_source(socket, stack=stack)
    if node is None:
        return False
    if node.bl_idname == 'ShaderNodeVolumeInfo':
        return grid == 'density' and out.name == 'Density'
    return (node.bl_idname == 'ShaderNodeAttribute' and node.attribute_type == 'GEOMETRY'
            and node.attribute_name == grid and out.name == 'Fac')


def _emission_strength(ctx, ref, grid):
    """Allow a direct density link or density times an unclamped constant.

    Cycles does not implicitly multiply Principled emission by density.
    Uniform emission on the extra interpolation halo would change its
    physical support, so only density-driven VDB emission is representable.
    """
    socket = ref.node.inputs['Emission Strength']
    if grid and socket.is_linked:
        if _density_source(socket, ref.stack, grid):
            return 1.
        node, _, group = _resolve.trace_source(socket, stack=ref.stack)
        if node and node.bl_idname == 'ShaderNodeMath' and node.operation == 'MULTIPLY' and not node.use_clamp:
            for i in (0, 1):
                if _density_source(node.inputs[i], group, grid):
                    return max(0., _constant(ctx, _resolve.NodeRef(node, group), 1 - i))
    value = max(0., _constant(ctx, ref, 'Emission Strength'))
    if grid and value:
        raise ConversionError('OpenVDB emission needs its density grid linked to Emission Strength.')
    return value


def _blackbody(ctx, ref, grid):
    intensity = _constant(ctx, ref, 'Blackbody Intensity')
    if intensity <= 0.:
        return np.zeros(3)
    attribute = ref.node.inputs.get('Temperature Attribute')
    if grid or (attribute and (attribute.is_linked or attribute.default_value not in ('', 'temperature'))):
        raise ConversionError('Blackbody emission with a temperature field requires spatial evaluation.')
    from .blackbody import scene_linear
    t = max(0., _constant(ctx, ref, 'Temperature'))
    # Cycles svm_node_principled_volume uses micrometre radiometric units
    # and linearly interpolates between 1 and T^4 before multiplying tint.
    scale = 5.670373e-14 / math.pi * (1. + intensity * (t ** 4 - 1.))
    return max(0., scale) * _constant(ctx, ref, 'Blackbody Tint') * scene_linear(t)


def _coefficient_terms(ctx, socket, stack, factor, grid):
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
            yield from _coefficient_terms(ctx, branch, group, factor * w, grid)
        return

    if grid and kind != 'ShaderNodeVolumePrincipled':
        raise ConversionError('An OpenVDB volume requires Principled Volume with a density attribute.')

    def read(name):
        return _constant(ctx, ref, name)

    # Match Cycles kernel/svm/closure.h. The absorption-only node uses the
    # complement of the UI color. The scatter-only node has unit albedo.
    e = np.zeros(3)
    if kind == 'ShaderNodeEmission':
        a, s = np.zeros(3), np.zeros(3)
        e = read('Strength') * read('Color')
    elif kind == 'ShaderNodeVolumeCoefficients':
        e = read('Emission Coefficients')
        a = read('Absorption Coefficients')
        s = read('Scatter Coefficients')
    elif kind in {'ShaderNodeVolumeAbsorption', 'ShaderNodeVolumeScatter',
                  'ShaderNodeVolumePrincipled'}:
        density = max(0., read('Density'))
        color = read('Color')
        if kind == 'ShaderNodeVolumeAbsorption':
            a, s = (1. - color) * density, np.zeros(3)
        elif kind == 'ShaderNodeVolumeScatter':
            a, s = np.zeros(3), color * density
        else:
            strength = _emission_strength(ctx, ref, grid)
            if strength:
                e = read('Emission Color') * strength
            e += _blackbody(ctx, ref, grid)
            for name in ('Color Attribute', 'Density Attribute'):
                slot = node.inputs.get(name)
                if slot is None:
                    continue
                attr = slot.default_value
                if slot.is_linked or (name == 'Color Attribute' and attr):
                    raise ConversionError(f'Unsupported volume attribute {name!r}.')
                if name == 'Density Attribute':
                    if grid and attr != grid:
                        raise ConversionError(f'Expected density attribute {grid!r}.')
                    if not grid and attr not in ('', 'density'):
                        raise ConversionError(f'Unknown volume density attribute {attr!r}.')
            absorb = np.sqrt(np.maximum(0., read('Absorption Color')))
            a = np.maximum(1. - color, 0.) * np.maximum(1. - absorb, 0.) * density
            s = color * density
    else:
        raise ConversionError(f'Unsupported volume closure {kind!r}.')
    if np.any(a < 0.) or np.any(s < 0.) or np.any(e < 0.):
        raise ConversionError('Negative volume coefficients cannot be transported.')
    yield a * factor, s * factor, e * factor, _phase(ctx, ref) if s.any() else None


def coefficients(ctx, socket, grid=None):
    absorption = np.zeros(3)
    scattering = np.zeros(3)
    phase = None
    emission = np.zeros(3)
    for a, s, e, p in _coefficient_terms(ctx, socket, (), 1., grid):
        if p is not None:
            if phase is not None and phase != p:
                raise ConversionError('Mixed phase functions need spectral scattering weights.')
            phase = p
        absorption += a
        scattering += s
        emission += e
    if emission.any():
        import mitsuba as mi
        if not hasattr(mi.Medium, 'has_emission'):
            raise ConversionError('Volume emission requires the paired renderer with emitting media.')
        if 'rgb' not in mi.variant():
            raise ConversionError('The Cycles emission coefficients require RGB transport.')
        if not np.isfinite(emission).all() or emission.max() > np.finfo(np.float32).max:
            raise ConversionError('Volume emission exceeds the supported radiance range.')
    sigma_t = scattering + absorption
    albedo = np.divide(scattering, sigma_t, out=np.zeros(3), where=sigma_t > 0.)
    return sigma_t, albedo, phase, emission


def _spectrum(ctx, color):
    if np.all(color == color[0]):
        return float(color[0])
    return ctx.spectrum(color.tolist())


def homogeneous(ctx, socket, *, infinite=False):
    sigma_t, albedo, phase, emission = coefficients(ctx, socket)
    scale = float(sigma_t.max())
    if not scale and not emission.any():
        return None
    if infinite and np.any((sigma_t == 0.) & (emission > 0.)):
        raise ConversionError('World volume emission needs extinction in every emitting channel.')
    scale = scale or 1.
    params = {'type': 'homogeneous', 'scale': scale,
              'sigma_t': _spectrum(ctx, sigma_t / scale),
              'albedo': _spectrum(ctx, albedo)}
    if emission.any():
        params['emission_scale'] = float(emission.max())
        params['emission'] = _spectrum(ctx, emission / emission.max())
    if phase:
        params['phase'] = phase
    return params


def begin(ctx, integrator, scene, layer):
    """Keep per-scene state out of node conversion and reset it on reuse."""
    ctx.medium_integrator = integrator
    ctx.volume_materials = {}
    ctx.volume_bounds = []
    ctx.camera_volumes = []
    ctx.world_medium = None
    ctx.use_volumes = getattr(layer, 'use_volumes', True)
    ctx.volume_scene = scene
    ctx.volumes_enabled = False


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
        params = homogeneous(ctx, socket, infinite=True)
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
    with material_scope(ctx, owner):
        params = homogeneous(ctx, socket) if ctx.use_volumes else None
    ctx.volume_materials[key] = _store(ctx, params) if params is not None else None


def materialx_interior(ctx, owner, params):
    """Use the same checked medium lifecycle as native Blender volumes."""
    if not hasattr(ctx, 'medium_integrator'):
        raise ConversionError('MaterialX interior requires scene-level medium export.')
    key = material_id(owner, ctx)
    if key in ctx.volume_materials or volume_socket(owner) is not None:
        raise ConversionError('A MaterialX interior conflicts with the Blender Volume connection.')
    if ctx.use_volumes:
        if ctx.world_medium is not None:
            raise ConversionError('A MaterialX interior and world volume need combined '
                                  'extinction, scattering and emission coefficients.')
        ctx.volume_materials[key] = _store(ctx, params)
    else:
        ctx.log(f'View Layer volumes are disabled. Omitting the interior of "{owner.name}".', 'INFO')
        ctx.volume_materials[key] = None


def check_visibility(obj):
    flags = ('camera', 'diffuse', 'glossy', 'transmission', 'volume_scatter', 'shadow')
    if not all(getattr(obj, 'visible_' + flag, True) for flag in flags):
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


def bind_boundary(ctx, entry, bsdf):
    interior = ctx.volume_materials.get(bsdf)
    if interior is not None:
        entry['interior'] = interior.copy()
        if ctx.world_medium is not None:
            entry['exterior'] = ctx.world_medium.copy()


def sensor(ctx, params, instance):
    if ctx.world_medium is not None:
        params['medium'] = ctx.world_medium.copy()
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


def _density(data, modified, attribute, channels):
    """The helper loads OpenVDB in its own Nix closure to avoid ABI conflicts."""
    tool = os.environ.get('MI_VDB_DENSITY') or shutil.which('mi-vdb-density')
    if not tool:
        raise ConversionError('OpenVDB export requires mi-vdb-density on PATH or MI_VDB_DENSITY.')
    if not data.grids.is_loaded and not data.grids.load():
        raise ConversionError(f'{data.name}: loading volume failed: {data.grids.error_message}')
    if data.grids.get(attribute) is None:
        raise ConversionError(f'{data.name}: missing volume attribute {attribute!r}.')
    with tempfile.TemporaryDirectory(prefix='mitsuba-vdb-') as directory:
        source = data.grids.frame_filepath
        if modified or data.packed_file or not source:
            # Evaluated grids may differ from the file on disk.
            source = str(Path(directory) / 'evaluated.vdb')
            if not data.grids.save(filepath=source):
                raise ConversionError(f'{data.name}: could not save evaluated volume.')
        raw = Path(directory) / 'samples.f32'
        # Bound the size before expanding the sparse tree. Budget for up
        # to 256 MiB of float data, with lower caps for multichannel fields.
        budget = (64 * 1024 ** 2) // channels
        try:
            run = subprocess.run([tool, source, attribute, str(raw), str(budget)],
                                 check=True, text=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            raise ConversionError(f'{data.name}: OpenVDB import failed: {e.stderr.strip()}') from e
        except OSError as e:
            raise ConversionError(f'Cannot start OpenVDB reader: {e}') from e
        meta = json.loads(run.stdout)
        shape = tuple(meta['shape_zyx'])
        if len(shape) != 3 or min(shape) < 1 or math.prod(shape) > budget:
            raise ConversionError(f'{data.name}: invalid VDB dimensions {shape!r}.')
        values = np.fromfile(raw, dtype=np.float32).reshape((*shape, 1))
        return values, Matrix(meta['unit_to_object'])


def _grid_material(ctx, obj):
    slots = obj.material_slots
    mat = ctx.material_override or (slots[0].material if slots else None)
    if mat is None:
        # Cycles' default_volume is an unmodified PrincipledVolumeNode.
        return 'density', np.ones(3), np.full(3, 0.5), None, np.zeros(3)
    if getattr(getattr(mat, 'cycles', None), 'volume_interpolation', 'LINEAR') != 'LINEAR':
        raise ConversionError(f'{mat.name}: cubic volume interpolation is unsupported.')
    output = mat.node_tree.get_output_node('CYCLES') if uses_nodes(mat) else None
    if output and output.inputs['Surface'].is_linked:
        raise ConversionError(f'{mat.name}: OpenVDB with a surface closure is unsupported.')
    socket = volume_socket(mat)
    if socket is None:
        return None
    node, _, _ = _resolve.trace_source(socket)
    attribute = 'density'
    if node and node.bl_idname == 'ShaderNodeVolumePrincipled':
        attribute = node.inputs['Density Attribute'].default_value
        if not attribute:
            raise ConversionError(f'{mat.name}: expected a named density attribute.')
    return (attribute, *coefficients(ctx, socket, grid=attribute))


def export_grid(ctx, instance):
    """Attach a trilinear density field to its exact world-space unit cube."""
    import bmesh
    import mitsuba as mi
    obj = instance.object
    if ctx.motion is not None:
        raise ConversionError(f'{obj.name}: OpenVDB motion over a shutter is unsupported.')
    check_visibility(obj)
    material_spec = _grid_material(ctx, obj)
    if material_spec is None:
        return
    attribute, sigma_t, albedo, phase, emission = material_spec
    scale = float(sigma_t.max())
    if scale == 0. and not emission.any():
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
    color = not np.all(sigma_t == sigma_t[0])
    colored_emission = not np.all(emission == emission[0])
    if color and 'spectral' in mi.variant():
        raise ConversionError('Spectral extinction requires a physical spectral density model.')
    data = obj.data
    channels = (3 if color else 1) + (3 if colored_emission else 1) * int(emission.any())
    values, unit = _density(data, bool(obj.modifiers), attribute, channels)
    # A reflected VDB transform can be preserved with a sample-axis
    # reversal. The boundary itself must always point outward.
    transform = instance.matrix_world @ unit
    if transform.to_3x3().determinant() < 0:
        values = np.ascontiguousarray(values[:, :, ::-1, :])
        transform = (transform @ Matrix.Translation((1., 0., 0.))
                     @ Matrix.Diagonal((-1., 1., 1., 1.)))
    if not transform.to_3x3().determinant() > 0:
        raise ConversionError(f'{data.name}: singular density transform.')
    maximum = float(values.max())
    if maximum == 0.:
        return
    values /= maximum
    source_values = values
    if color:
        values = values * np.asarray(sigma_t / scale, dtype=np.float32)
    scale_factor = maximum
    if data.render.space == 'OBJECT':
        # Match Cycles scene/object.cpp::object_volume_density for nonuniform scale.
        diagonal = Vector((1., 1., 1.)).normalized()
        scale_factor /= (instance.matrix_world.to_3x3() @ diagonal).length
    scale *= scale_factor

    # Mitsuba cube spans [-1,1]^3, gridvolume spans [0,1]^3. Use the
    # same affine map for both including the translated sample centers.
    cube = transform @ Matrix.Translation((.5, .5, .5)) @ Matrix.Scale(.5, 4)
    filename = Path('volumes') / f'density-{ctx.counter}.vol'
    path = Path(ctx.directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    mi.VolumeGrid(values).write(str(path))
    grid = {'type': 'gridvolume', 'filename': filename.as_posix(),
            'to_world': ctx.transform_matrix(transform), 'filter_type': 'trilinear',
            'wrap_mode': 'clamp', 'raw': color, 'accel': False}
    medium = {'type': 'heterogeneous', 'sigma_t': grid, 'scale': scale,
              'albedo': _spectrum(ctx, albedo)}
    if emission.any():
        if colored_emission:
            source_values = source_values * np.asarray(emission / emission.max(), dtype=np.float32)
        emission_file = filename.with_name('emission-' + filename.name)
        mi.VolumeGrid(source_values).write(str(Path(ctx.directory) / emission_file))
        medium['emission'] = dict(grid, filename=emission_file.as_posix(), raw=colored_emission)
        medium['emission_scale'] = float(emission.max()) * scale_factor
        # Keep a nonzero collision rate even in a luminous but clear grid.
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
