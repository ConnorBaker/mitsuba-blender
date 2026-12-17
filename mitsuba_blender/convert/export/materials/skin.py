"""Export the bounded native Random Walk Skin closure on a closed mesh."""

from copy import deepcopy

import numpy as np


def unsupported(message):
    from ....io.exporter.export_context import ExportLoss
    raise ExportLoss('principled_subsurface', message)


def parameters(ctx, ref, material, visibility):
    """Recognize only the directly connected, unlayered Cycles Skin closure."""
    node = ref.node
    if (node.type != 'BSDF_PRINCIPLED' or
            node.subsurface_method != 'RANDOM_WALK_SKIN'):
        return None
    inputs = node.inputs
    weight = inputs['Subsurface Weight']
    thin_wall = inputs['Thin Wall']
    if (not weight.is_linked and weight.default_value == 0. or
            not thin_wall.is_linked and thin_wall.default_value):
        return None
    if (ref.stack or visibility is not None or ctx.automatic_bump is not None or
            not ctx.use_cycles_surface or ctx.reconstruct_rgb_spectra):
        unsupported(f'Material "{material.name}" needs a direct vacuum Cycles '
                     'Skin surface in the CUDA RGB export.')
    constants = {
        'Subsurface Weight': 1., 'Subsurface Anisotropy': 0., 'Thin Wall': 0.,
        'Metallic': 0., 'Transmission Weight': 0.,
        'Coat Weight': 0., 'Sheen Weight': 0., 'Alpha': 1., 'Thin Film Thickness': 0.,
    }
    for name, value in constants.items():
        socket = inputs[name]
        if socket.is_linked or socket.default_value != value:
            unsupported(f'Material "{material.name}" requires constant {name}={value} '
                         'for full-weight, unlayered owner-local Skin.')
    specular = inputs['Specular IOR Level']
    if specular.is_linked or specular.default_value not in (0., .5):
        unsupported(f'Material "{material.name}" needs constant zero or default '
                     'Specular IOR Level for owner-local Skin.')
    mixed_specular = specular.default_value == .5
    output = material.node_tree.get_output_node('CYCLES')
    if any(output.inputs[name].is_linked for name in ('Volume', 'Displacement', 'Thickness')):
        unsupported(f'Material "{material.name}" combines Skin with volume, '
                     'displacement, or authored thickness.')
    for name in ('Subsurface Radius', 'Subsurface Scale', 'Subsurface IOR'):
        if inputs[name].is_linked:
            unsupported(f'Material "{material.name}" requires a constant {name}.')
    radius = tuple(inputs['Subsurface Radius'].default_value)
    scale = float(inputs['Subsurface Scale'].default_value)
    ior = float(inputs['Subsurface IOR'].default_value)
    if (not np.isfinite((*radius, scale, ior)).all() or
            not all(r * scale >= 1.e-8 for r in radius) or not 1.01 <= ior <= 3.8):
        unsupported(f'Material "{material.name}" has unsupported Skin radii or IOR.')
    import mitsuba as mi
    if (mi.variant() != 'cuda_ad_rgb' or
            not hasattr(mi.Integrator, 'supports_owner_local_skin') or
            not mi.load_dict({'type': 'path'}).supports_owner_local_skin()):
        unsupported(f'Material "{material.name}" requires the paired CUDA RGB '
                     'renderer with owner-local Skin support.')
    if mixed_specular:
        if not hasattr(mi.BSDF, 'skin_mixture'):
            unsupported(f'Material "{material.name}" requires the paired renderer '
                         'with the Skin specular layer.')
        import bpy
        cycles = getattr(bpy.context.scene, 'cycles', None)
        if cycles is not None and not cycles.caustics_reflective:
            unsupported(f'Material "{material.name}" needs reflective caustics for '
                         'the paired Skin specular layer.')
    fields = {'radius': mi.ScalarVector3f(*radius), 'scale': scale, 'ior': ior}
    if mixed_specular:
        fields['skin_specular_layer'] = True
    return fields


def opaque_boundary(ctx, bsdf):
    """Prove a neighboring material slot has no transmissive boundary."""
    kind = bsdf.get('type') if isinstance(bsdf, dict) else None
    if kind == 'ref':
        return opaque_boundary(ctx, ctx.data_get(bsdf['id']))
    if kind in ('normalmap', 'bumpmap', 'twosided'):
        if 'bsdf' in bsdf:
            return opaque_boundary(ctx, bsdf['bsdf'])
        return all(opaque_boundary(ctx, bsdf.get(side)) for side in ('front', 'back'))
    if kind == 'mask':
        return bsdf['opacity'] == 1. and opaque_boundary(ctx, bsdf['bsdf'])
    if kind == 'blendbsdf':
        weight = bsdf['weight']
        return ((weight == 1. or opaque_boundary(ctx, bsdf['bsdf1'])) and
                (weight == 0. or opaque_boundary(ctx, bsdf['bsdf2'])))
    if kind == 'blender_principled':
        return (bsdf.get('alpha', 1.) == 1. and bsdf.get('transmission', 0.) == 0.
                and bsdf.get('thin_subsurface', 0.) == 0.)
    if kind == 'principled':
        return bsdf.get('spec_trans', 0.) == 0.
    return kind in ('diffuse', 'roughdiffuse', 'conductor', 'roughconductor',
                    'blender_glossy')


def check_geometry(ctx, mesh_data, matrix, name):
    """Reject unmatched or degenerate triangle edges across material splits."""
    corners, offsets = mesh_data.topology(None)
    if offsets is not None:
        unsupported(f'Skin owner "{name}" requires Blender triangulation.')
    indices = mesh_data.loop_vert if corners is None else mesh_data.loop_vert[corners]
    indices = indices.reshape(-1, 3)
    # Use positions rather than corner identities. Split normals, UV seams and
    # material slots may duplicate corners without opening the owner.
    world = np.asarray(ctx.axis_mat @ matrix, dtype=np.float32)
    positions = np.asarray(mesh_data.positions, dtype=np.float32) @ world[:3, :3].T + world[:3, 3]
    if not np.isfinite(positions).all():
        unsupported(f'Skin owner "{name}" requires finite world geometry.')
    if mesh_data.uvs is not None and not np.isfinite(mesh_data.uvs).all():
        unsupported(f'Skin owner "{name}" requires finite evaluated UVs.')
    _, weld = np.unique(positions, axis=0, return_inverse=True)
    triangles = weld[indices]
    p = positions[indices]
    area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    if not np.isfinite(area).all() or not np.all(np.any(area != 0., axis=1)):
        unsupported(f'Skin owner "{name}" requires nondegenerate triangles.')
    edges = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                  return_inverse=True, return_counts=True)
    forward = np.bincount(inverse, weights=edges[:, 0] < edges[:, 1], minlength=len(counts))
    if not np.all(counts == 2) or not np.all(forward == 1):
        unsupported(f'Skin owner "{name}" needs a closed, consistently oriented triangle surface.')


def shadow_geometry(ctx, obj, mesh, matrix):
    """Preserve native Blender grazing-ray metadata for a smooth Skin owner."""
    from ..triangle_normals import sharp_faces

    value = getattr(obj, 'shadow_terminator_geometry_offset', None)
    if value is None or not np.isfinite(value) or value < 0.:
        unsupported(f'Skin owner "{obj.name}" needs a valid native shadow geometry cutoff.')
    if value == 0.:
        return {}
    if sharp_faces(mesh) is not None:
        unsupported(f'Skin owner "{obj.name}" needs smooth triangles for the shadow geometry offset.')
    linear = np.asarray((ctx.axis_mat @ matrix).to_3x3(), dtype=np.float64)
    if not np.isfinite(linear).all() or np.linalg.det(linear) <= 0.:
        unsupported(f'Skin owner "{obj.name}" needs a finite positive shadow geometry transform.')
    gram = linear.T @ linear
    squared_scale = np.trace(gram) / 3.
    settings = {'skin_shadow_geometry_offset': value}
    if not np.allclose(gram, np.eye(3) * squared_scale, rtol=0., atol=2.e-6 * squared_scale):
        # Cycles keeps geometry with a surface BSSRDF in object space.
        settings['skin_shadow_geometry_frame'] = ctx.transform_matrix(matrix)
    return settings


def bind(ctx, name, fields, bsdf_id):
    path = ctx.medium_integrator
    if path['type'] != 'path' or ctx.volumes_enabled or ctx.material_override is not None:
        unsupported(f'Skin owner "{name}" requires a static mesh in a vacuum surface path.')
    bsdf = ctx.data_get(bsdf_id)
    if bsdf is None or bsdf['type'] != 'blender_principled':
        unsupported(f'Skin owner "{name}" requires an unwrapped Principled surface.')
    entry = dict(fields, skin_owner=ctx.create_ref(f'mesh-{name}'),
                 entry_color=deepcopy(bsdf['base_color']),
                 bump_map_correction=bsdf['bump_map_correction'])
    if 'normalmap' in bsdf:
        entry['normal'] = deepcopy(bsdf['normalmap'])

    if ctx.skin_owner is not None:
        import mitsuba as mi

        if (not hasattr(mi.Integrator, 'supports_multiple_skin_owners') or
                not mi.load_dict({'type': 'path'}).supports_multiple_skin_owners()):
            unsupported(f'Skin owner "{name}" needs a renderer supporting multiple static owners.')
        index = path.get('skin_owner_count', 1)
        path.update((f'{key}_{index}', value) for key, value in entry.items())
        path['skin_owner_count'] = index + 1
    else:
        path.update(entry)
        ctx.skin_owner = name

    if fields.get('skin_specular_layer'):
        bsdf['owner_local_skin_layer'] = True


def finish(ctx):
    if ctx.skin_owner is not None and (ctx.volumes_enabled or
                                      ctx.medium_integrator['type'] != 'path'):
        unsupported(f'Skin owner "{ctx.skin_owner}" requires a vacuum surface path.')
