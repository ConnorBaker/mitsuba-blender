"""The closed owner gate welds split corners and rejects open or flipped faces."""

from types import SimpleNamespace

from mathutils import Matrix
import numpy as np
import pytest


def test_skin_triangle_topology(mi_addon):
    from bl_ext.user_default.mitsuba_blender.convert.export.materials import skin
    from bl_ext.user_default.mitsuba_blender.io.exporter.export_context import ExportLoss

    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    corners = p[faces].reshape(-1, 3)
    ctx = SimpleNamespace(axis_mat=Matrix.Identity(4))
    # Export may triangulate polygons by reordering the source corners.
    order = np.roll(np.arange(len(corners)), 2)
    tri_loops = np.argsort(order)
    mesh = SimpleNamespace(positions=corners, loop_vert=order, uvs=None,
                           topology=lambda _: (tri_loops, None))
    skin.check_geometry(ctx, mesh, Matrix.Identity(4), 'split tetrahedron')

    mesh.topology = lambda _: (tri_loops[:-3], None)
    with pytest.raises(ExportLoss, match='closed, consistently oriented'):
        skin.check_geometry(ctx, mesh, Matrix.Identity(4), 'open tetrahedron')

    flipped = tri_loops.copy()
    flipped[:3] = flipped[:3][::-1]
    mesh.topology = lambda _: (flipped, None)
    with pytest.raises(ExportLoss, match='closed, consistently oriented'):
        skin.check_geometry(ctx, mesh, Matrix.Identity(4), 'flipped tetrahedron')


def test_skin_adjacent_slot_opacity(mi_addon):
    from bl_ext.user_default.mitsuba_blender.convert.export.materials import skin

    ordinary = {'type': 'blender_principled', 'base_color': .4}
    ctx = SimpleNamespace(data_get={'ordinary': ordinary}.get)
    wrapped = {'type': 'normalmap', 'bsdf': {'type': 'ref', 'id': 'ordinary'}}
    assert skin.opaque_boundary(ctx, wrapped)
    ordinary['alpha'] = .5
    assert not skin.opaque_boundary(ctx, wrapped)
    ordinary.update(alpha=1., transmission=.5)
    assert not skin.opaque_boundary(ctx, wrapped)

    diffuse = {'type': 'diffuse'}
    sheet = {'type': 'mask', 'opacity': .5, 'bsdf': diffuse}
    assert skin.opaque_boundary(ctx, {'type': 'twosided', 'bsdf': diffuse})
    assert not skin.opaque_boundary(ctx, {'type': 'twosided', 'front': diffuse, 'back': sheet})
    assert skin.opaque_boundary(ctx, {'type': 'blendbsdf', 'weight': 0.,
                                      'bsdf1': diffuse, 'bsdf2': sheet})
