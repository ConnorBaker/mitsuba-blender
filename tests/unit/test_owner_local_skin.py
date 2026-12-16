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
    mesh = SimpleNamespace(positions=corners, loop_vert=np.arange(len(corners)), uvs=None)
    skin.check_geometry(ctx, mesh, Matrix.Identity(4), 'split tetrahedron')

    mesh.loop_vert = np.arange(0, len(corners)-3)
    with pytest.raises(ExportLoss, match='closed, consistently oriented'):
        skin.check_geometry(ctx, mesh, Matrix.Identity(4), 'open tetrahedron')

    mesh.loop_vert = np.arange(len(corners))
    mesh.loop_vert[:3] = mesh.loop_vert[:3][::-1]
    with pytest.raises(ExportLoss, match='closed, consistently oriented'):
        skin.check_geometry(ctx, mesh, Matrix.Identity(4), 'flipped tetrahedron')
