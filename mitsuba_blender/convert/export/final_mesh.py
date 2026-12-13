"""Static, already tessellated object-space triangles from a render engine.

Each entry is keyed by the original object's session_uid. Positions and the
transform belong to the object. Normals and active UVs are face-varying,
with three consecutive corners per triangle. Other attributes must never
be read from the original mesh using the new indices.
"""

import numpy as np

from . import media
from .. import ConversionError
from ...compat import uses_nodes


def _array(mesh, key, dtype, *shape):
    value = mesh.get(key)
    if (not isinstance(value, np.ndarray) or value.dtype != dtype or
            value.ndim != len(shape) or not value.size or
            any(n is not None and n != s for n, s in zip(shape, value.shape)) or
            not value.flags.c_contiguous or value.flags.writeable or
            (dtype == np.float32 and not np.isfinite(value).all())):
        raise ConversionError(f'Invalid final mesh array "{key}" on "{mesh.get("name")}".')
    return value


def _displacement(mat):
    if mat and uses_nodes(mat):
        output = mat.node_tree.get_output_node('CYCLES')
        if output and output.inputs['Displacement'].is_linked:
            return mat.displacement_method
    return None


def _needs_instance(normals, linear):
    # Cycles interpolates local normals before transforming them. Baking
    # into a packed mesh normalizes each transformed corner first. These
    # commute when all three lengths on each face agree.
    metric = linear.T @ linear
    if np.allclose(metric, np.eye(3) * metric[0, 0], rtol=0.,
                   atol=1e-6 * metric[0, 0]):
        return False
    inverse = np.linalg.inv(linear)
    for start in range(0, len(normals), 3 * 65536):
        values = normals[start:start + 3 * 65536] @ inverse
        lengths = np.linalg.norm(values, axis=1).reshape(-1, 3)
        if not np.allclose(lengths, lengths[:, :1], rtol=2e-6, atol=0.):
            return True
    return False


def validate(mesh, obj, matrix, materials):
    """Check the live occurrence and the arrays before passing any pointer to Mitsuba."""
    source = obj.original
    name = source.name_full
    uids = [mat.original.session_uid if mat else 0 for mat in materials]
    if (obj.type != 'MESH' or mesh.get('uid') != source.session_uid or
            mesh.get('name') != name or mesh.get('material_uids') != uids):
        raise ConversionError(f'Object or material slots changed on final mesh "{name}".')
    if any(media.volume_socket(mat) is not None for mat in materials):
        raise ConversionError(f'Final mesh "{name}" cannot be a medium boundary.')
    transform = _array(mesh, 'matrix_world', np.float32, 4, 4)
    if (matrix is None or not np.allclose(transform, matrix, rtol=1e-6, atol=1e-6) or
            np.linalg.det(transform[:3, :3].astype(np.float64)) == 0):
        raise ConversionError(f'Transform changed or is singular on final mesh "{name}".')
    mods = source.modifiers
    adaptive = bool(mods and mods[-1].type == 'SUBSURF' and mods[-1].show_render and
                    getattr(mods[-1], 'use_adaptive_subdivision', False))
    if mesh.get('adaptive') is not adaptive:
        raise ConversionError(f'Adaptive subdivision changed on final mesh "{name}".')
    assignments = _array(mesh, 'prim_mats', np.int32, None)
    if assignments.min() < 0 or assignments.max() >= max(1, len(materials)):
        raise ConversionError(f'Invalid material index on final mesh "{name}".')
    methods = {_displacement(materials[i]) for i in np.unique(assignments)} if materials else set()
    if mesh.get('displaced') is not bool(methods & {'DISPLACEMENT', 'BOTH'}):
        raise ConversionError(f'Displacement changed on final mesh "{name}".')
    positions = _array(mesh, 'positions', np.float32, None, 3)
    count = 3 * len(assignments)
    if mesh.get('generated') is not None:
        _array(mesh, 'generated', np.float32, len(positions), 3)
    if ('BOTH' in methods or mesh.get('undisplaced_positions') is not None
            or mesh.get('undisplaced_normals') is not None):
        _array(mesh, 'undisplaced_positions', np.float32, len(positions), 3)
        original = _array(mesh, 'undisplaced_normals', np.float32, count, 3)
        if not np.allclose(np.linalg.norm(original, axis=1), 1, rtol=1e-5, atol=1e-6):
            raise ConversionError(f'Non-unit undisplaced normals on final mesh "{name}".')
    indices = _array(mesh, 'loop_vert', np.int32, count)
    if indices.min() < 0 or indices.max() >= len(positions):
        raise ConversionError(f'Invalid corner index on final mesh "{name}".')
    normals = _array(mesh, 'normals', np.float32, count, 3)
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, rtol=1e-5, atol=1e-6):
        raise ConversionError(f'Non-unit normals on final mesh "{name}".')
    active = next((layer.name for layer in obj.data.uv_layers if layer.active_render), None)
    if mesh.get('uv_name') != active or (mesh.get('uvs') is None) != (active is None):
        raise ConversionError(f'Active render UV changed on final mesh "{name}".')
    if active is not None:
        _array(mesh, 'uvs', np.float32, count, 2)
    # BOTH evaluates a second, undisplaced point at the *same* barycentric
    # coordinates. Instances retain these independently of shading position.
    return 'BOTH' in methods or _needs_instance(normals, transform[:3, :3].astype(np.float64))


def _base_chart(positions, uvs):
    """Original dP/du and dP/dv in exactly the chart used by Mesh::compute_surface_interaction."""
    a = positions[:, 1] - positions[:, 0]
    b = positions[:, 2] - positions[:, 0]
    if uvs is None:
        return a, b
    # Subtract in the mesh's precision, then compute the difference of
    # products in double. This matches the renderer's compensated area.
    uv = np.asarray(uvs, dtype=np.float32)
    du, dv = (uv[:, 1] - uv[:, 0]).astype(np.float64).T
    su, sv = (uv[:, 2] - uv[:, 0]).astype(np.float64).T
    det = (du * sv - dv * su).astype(np.float32).astype(np.float64)
    valid = det != 0.
    # The renderer falls back to a barycentric chart for collapsed UVs.
    scale = np.where(valid, det, 1.)[:, None]
    x = (sv[:, None] * a - dv[:, None] * b) / scale
    y = (du[:, None] * b - su[:, None] * a) / scale
    return np.where(valid[:, None], x, a), np.where(valid[:, None], y, b)


def attach_base_chart(mesh, data, mask):
    """Keep both undisplaced tangents per primitive without splitting shared vertices."""
    count = int(mesh.face_count())
    selected = np.flatnonzero(mask) if mask is not None else np.arange(data.prim_count)
    if count != len(selected):
        raise ConversionError('Undisplaced differential chart requires one entry per triangle.')
    loops = data.loop_vert.reshape(-1, 3)
    uvs = None if data.uvs is None else data.uvs.reshape(-1, 3, 2)
    first = np.empty((count, 3), dtype=np.float32)
    second = np.empty_like(first)
    for start in range(0, count, 65536):
        rows = slice(start, start + 65536)
        faces = selected[rows]
        local = data.undisplaced_positions[loops[faces]].astype(np.float64)
        first[rows], second[rows] = _base_chart(local, uvs[faces] if uvs is not None else None)
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ConversionError('Unrepresentable undisplaced surface derivatives.')
    mesh.add_attribute('face_blender_base_dpdu', first)
    mesh.add_attribute('face_blender_base_dpdv', second)


class FinalMeshes:
    """Single-use view of an optional mapping for one conversion."""

    def __init__(self, source, depsgraph):
        self.meshes = {}
        self.used = set()
        self.local_shading = set()
        if source is None:
            return
        if callable(source):
            source = source(depsgraph)
        self.meshes = dict(source)
        if not self.meshes or not all(type(k) is int and k > 0 and isinstance(v, dict)
                                      for k, v in self.meshes.items()):
            raise ConversionError('Expected final meshes keyed by positive object session IDs.')
        if depsgraph.view_layer.material_override or depsgraph.scene.render.use_motion_blur:
            raise ConversionError('Final meshes require static geometry without material overrides.')

    def check_instance(self, instance, count):
        if self.meshes and instance.object.original.session_uid in self.meshes:
            if count != 1 or instance.is_instance:
                raise ConversionError('Final meshes require a single uninstanced occurrence.')

    def take(self, obj, matrix, materials):
        if not self.meshes:
            return None
        uid = obj.original.session_uid
        if uid in self.used:
            raise ConversionError(f'Duplicate final mesh occurrence "{obj.name_full}".')
        mesh = self.meshes.get(uid)
        if mesh is not None:
            if validate(mesh, obj, matrix, materials):
                self.local_shading.add(uid)
            self.used.add(uid)
        return mesh

    def finish(self):
        unused = self.meshes.keys() - self.used
        if unused:
            raise ConversionError(f'Unused final mesh object IDs {sorted(unused)}.')
