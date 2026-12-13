"""Tangent frames for explicitly selected Blender UV layers."""

from hashlib import blake2s

import numpy as np

from ... import ConversionError
from ..triangle_normals import split_sharp_normals

TANGENT = 'vertex_hsr_tangent_'


def tangent_attribute(name):
    if not name:
        return TANGENT + 'active'
    return TANGENT + blake2s(name.encode('utf-8'), digest_size=12).hexdigest()


def _triangle_corners(data):
    """A polygon loop can have opposite handedness in two incident triangles."""
    original = data.tri_loops.ravel().copy() if data.tri_loops is not None else None
    split_sharp_normals(data)
    if original is not None:
        indices = data.tri_loops.ravel()
        data.loop_vert = data.loop_vert[indices]
        data.normals = data.normals[indices]
        if data.uvs is not None:
            data.uvs = data.uvs[indices]
        data.colors = [(key, values[indices]) for key, values in data.colors]
        data.all_triangles = True
        data.tri_loops = None
    return original


def _chart(data, uv):
    """Generate the renderer's MikkTSpace tangents before splitting material slots."""
    import mitsuba as mi

    if not np.isfinite(uv).all():
        raise ConversionError('Nonfinite UVs in a named normal map.')
    # Generate a second tangent frame only. Keep the active UVs on the
    # exported mesh and avoid modifying the live Blender dependency graph.
    helper = mi.Mesh('tangent-frame')
    helper.from_corners(positions=data.positions, corner_vertex=data.loop_vert,
                        normals=data.normals, texcoords=uv)
    tangents = np.asarray(helper.tangents())[np.asarray(helper.faces()).ravel()]
    triangles = uv.reshape(-1, 3, 2).astype(np.float64)
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    signs = np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).astype(np.float32)
    if not np.isfinite(tangents).all():
        raise ConversionError('Nonfinite tangents in a named normal map.')
    return tangents, signs


def attach_tangents(ctx, mesh, data, frames, displaced):
    """Attach signed, per-corner object-space tangents on the final topology."""
    existing = {'vertex_' + name for name, _ in data.colors}
    layers = {tangent_attribute(layer.name): layer for layer in mesh.uv_layers}
    if len(layers) != len(mesh.uv_layers):
        raise ConversionError(f'UV layer name collision on mesh "{mesh.name}".')
    source = _triangle_corners(data)
    for name in sorted(frames):
        if name in existing or name + '_sign' in existing:
            raise ConversionError(f'Mesh "{mesh.name}" already uses reserved tangent attributes.')
        uv = None
        if name == tangent_attribute('') and not displaced:
            uv = data.uvs
        elif hasattr(data, 'final_uv'):
            if data.final_uv and name == tangent_attribute(data.final_uv):
                uv = data.uvs
        elif name in layers and not displaced:
            values = np.empty(2 * len(mesh.loops), dtype=np.float32)
            layers[name].uv.foreach_get('vector', values)
            uv = values.reshape(-1, 2)
            if source is not None:
                uv = uv[source]
        if uv is None:
            ctx.scene_loss('normal_uv_layer',
                f'Mesh "{mesh.name}" needs the requested UV layer and final positions '
                'for the Normal Map. Keeping the unperturbed normal.')
            tangents = np.zeros_like(data.normals)
            signs = np.zeros(data.prim_count, np.float32)
        else:
            tangents, signs = _chart(data, uv)
            if any(np.any(signs[mask] == 0) for mask in frames[name]):
                ctx.scene_loss('normal_uv_layer',
                    f'Mesh "{mesh.name}" has a collapsed UV chart. Keeping '
                    'the unperturbed normal on those triangles.')
        key = name.removeprefix('vertex_')
        data.colors.append((key, tangents))
        data.colors.append((key + '_sign', np.repeat(signs, 3)))
