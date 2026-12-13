"""Cycles uses each triangle's own normal on sharp nonplanar faces."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _surface_probes(scene, triangles, custom, scale):
    material, shader = _surface(scene)
    obj = bpy.data.objects['Cube']
    mesh = bpy.data.meshes.new('Creased')
    points = [(0, 0, 0), (2, 0, 0), (2, 2, 1), (0, 2, 0),
              (3, 0, 0), (6, 0, 0), (6, 2, 0), (4, 1, .6), (3, 2, .1),
              (0, -3, 0), (2, -3, 0), (2, -1, .75), (0, -1, 0)]
    faces = [(0, 1, 2), (4, 5, 6), (9, 10, 11)] if triangles else [
        (0, 1, 2, 3), (4, 5, 6, 7, 8), (9, 10, 11, 12)]
    mesh.from_pydata(points, [], faces)
    obj.data = mesh
    obj.scale = scale
    mesh.materials.append(material)
    second = material.copy()
    second.node_tree.nodes[shader.name].inputs['Base Color'].default_value = (.7, .2, .1, 1.)
    mesh.materials.append(second)
    mesh.polygons[1].material_index = 1
    mesh.polygons[2].use_smooth = True
    if custom:
        normals = _unit(np.array([[.15, .17, 1.], [-.25, .19, 1.], [.19, -.22, 1.]]))
        mesh.normals_split_custom_set([normals[i % 3] for i in range(len(mesh.loops))])
        assert mesh.has_custom_normals
    assert [p.use_smooth for p in mesh.polygons] == [False, False, True]
    t = (np.arange(len(mesh.loops), dtype=np.float32) + .5) / len(mesh.loops)
    uv = np.stack((t, t**2), axis=1)
    tint = np.stack((t**2, 1 - t, t, np.ones_like(t)), axis=1)
    mesh.uv_layers.new(name='UVMap').uv.foreach_set('vector', uv.ravel())
    mesh.color_attributes.new('Tint', 'FLOAT_COLOR', 'CORNER').data.foreach_set('color', tint.ravel())
    mesh.update()
    mesh.calc_loop_triangles()
    bpy.context.view_layer.update()

    probes = []
    corners = np.array([n.vector[:] for n in mesh.corner_normals])
    assert len(corners) == len(mesh.loops)
    for tri in mesh.loop_triangles:
        loops = list(tri.loops)
        vertices = np.array(points)[list(tri.vertices)]
        center = vertices.mean(axis=0) * scale
        ng = _unit(np.array(tri.normal) / scale)
        ns = ng
        if mesh.polygons[tri.polygon_index].use_smooth:
            ns = _unit(_unit(corners[loops] / scale).mean(axis=0))
            if custom:
                assert np.linalg.norm(ns - ng) > .05
        elif not triangles and tri.polygon_index == 0:
            assert np.linalg.norm(_unit(corners[loops[0]] / scale) - ng) > .05
        probes.append((center, ng, ns, uv[loops].mean(axis=0), tint[loops, :3].mean(axis=0)))
    return probes


@pytest.mark.parametrize('render', [True, False])
@pytest.mark.parametrize('triangles,custom,scale', [
    (False, False, (1., 1., 1.)),
    (False, True, (-1., 1., 1.)),
    (True, True, (1., 1., 1.)),
])
def test_sharp_and_smooth_triangles(hsr_cuda_scene, tmp_path, render, triangles, custom, scale):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    assert mi.variant() == 'cuda_ad_rgb' and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    probes = _surface_probes(scene, triangles, custom, scale)
    converter = _export(exporter, tmp_path, render=render)
    with converter.bound_scene() as loaded:
        for p, ng, ns, uv, tint in probes:
            ray = mi.Ray3f(mi.Point3f(float(p[0]), float(p[1]), 3.), mi.Vector3f(0., 0., -1.))
            si = loaded.ray_intersect(ray)
            assert dr.all(si.is_valid())
            color = si.shape.eval_attribute_3('vertex_Tint', si)
            for actual, expected in ((si.p, p), (si.n, ng), (si.sh_frame.n, ns),
                                     (si.uv, uv), (color, tint)):
                np.testing.assert_allclose(np.asarray(actual).ravel(), expected, atol=8e-5)
