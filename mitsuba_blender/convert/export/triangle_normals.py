"""Preserve Cycles flat shading on Blender's tessellated faces."""

import numpy as np


def sharp_faces(mesh):
    """Cycles reads sharp_face per polygon, falling back to the normals domain."""
    attribute = mesh.attributes.get('sharp_face')
    count = len(mesh.polygons)
    if attribute is None:
        if getattr(mesh, 'normals_domain', None) != 'FACE':
            return None
        return np.ones(count, dtype=bool)
    sharp = np.empty(count, dtype=bool)
    attribute.data.foreach_get('value', sharp)
    return sharp if sharp.any() else None


def split_sharp_normals(data):
    """Replace polygon normals by triangle normals without losing corner attributes.

    Cycles uses Ng on a sharp triangle. A single loop can participate in
    multiple triangles with different Ng on a nonplanar quad or n-gon.
    Preserve the original loop pool for the unmodified triangles and add
    records only where the per-triangle direction actually differs.
    """
    sharp = data.sharp_triangles
    if sharp is None:
        return
    data.sharp_triangles = None
    # Run once per mesh, after explicit UV and local coordinate attributes
    # have been attached, before restricting topology to a material slot.
    selected = np.flatnonzero(sharp)
    extra, directions = [], []
    next_index = len(data.loop_vert)
    for start in range(0, len(selected), 32768):
        faces = selected[start:start + 32768]
        if data.tri_loops is None:
            loops = faces[:, None] * 3 + np.arange(3)
        else:
            loops = data.tri_loops[faces]
        vertices = data.positions[data.loop_vert[loops]].astype(np.float64)
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        # Zero-area triangles have no geometric normal and cannot be hit.
        valid = lengths > 0
        normals[valid] /= lengths[valid, None]
        normals = normals.astype(np.float32)
        different = np.any(np.abs(data.normals[loops] - normals[:, None]) >
                           8 * np.finfo(np.float32).eps, axis=(1, 2))
        changed = valid & different
        if not changed.any():
            continue
        if data.tri_loops is None:
            data.normals[loops[changed]] = normals[changed, None]
            continue
        corner_ids = loops[changed].ravel()
        extra.append(corner_ids)
        directions.append(normals[changed])
        end = next_index + len(corner_ids)
        if end > np.iinfo(np.int32).max:
            raise ValueError('Too many triangle corners for a Blender mesh.')
        data.tri_loops[faces[changed]] = np.arange(next_index, end, dtype=np.int32).reshape(-1, 3)
        next_index = end

    if not extra:
        return
    aliases = np.concatenate(extra)

    def expand(values):
        return np.concatenate((values, values[aliases]))

    old = data.normals
    data.normals = np.concatenate((old, np.repeat(np.concatenate(directions), 3, axis=0)))
    data.loop_vert = expand(data.loop_vert)
    if data.uvs is not None:
        data.uvs = expand(data.uvs)
    # The local normal used by Texture Coordinate is a view of this same pool.
    data.colors = [(name, data.normals if values is old else expand(values))
                   for name, values in data.colors]
