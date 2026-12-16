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
