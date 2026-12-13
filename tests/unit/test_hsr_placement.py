"""Per-placement object and camera graph semantics on CUDA."""

import importlib
from types import SimpleNamespace

import bpy
import numpy as np
import pytest
from mathutils import Matrix, Vector

from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface


def _field(converter, key='base_color'):
    shape, = _nodes(converter, 'packed')
    material = converter.export_ctx.data_get(shape['bsdf']['id'])
    return material[key]


def test_random_matches_cycles_hash(mi_addon):
    placement = importlib.import_module(mi_addon + '.convert.export._placement')
    # Values from Cycles 5.3.1 util/hash.h as used by blender/object.cpp.
    for name, value in [('Cube', 1344934367), ('Cube.001', 4048923697),
                        ('Café', 3848282450), ('Light', 387061666)]:
        assert placement._name_random(name) == value
    source = SimpleNamespace(object=None, random_id=-1073741824, is_instance=True)
    assert placement._random(source) == .75


@pytest.mark.parametrize('channel', ['Location', 'Color', 'Alpha', 'Random',
                                     'Object Index', 'Material Index'])
def test_shared_object_values(hsr_cuda_scene, tmp_path, channel):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    cube = bpy.data.objects['Cube']
    cube.color = (.25, .5, .625, .75)
    cube.location = (.125, .25, .5)
    cube.pass_index = 3
    mat.pass_index = 9
    other = cube.copy()
    other.location = (.75, .5, .25)
    other.color = (.875, .375, .125, .25)
    other.pass_index = 5
    scene.collection.objects.link(other)
    graph = mat.node_tree
    info = graph.nodes.new('ShaderNodeObjectInfo')
    output = info.outputs[channel]
    graph.links.new(output, shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    ctx = converter.export_ctx
    assert not ctx.accepted_losses and ctx.bindings.obj is None
    if channel == 'Material Index':
        group, = _nodes(converter, 'shapegroup')
        shapes = [s for s in group.values() if isinstance(s, dict) and s['type'] == 'packed']
        assert len(shapes) == 1 and len(_nodes(converter, 'instance')) == 2
    else:
        shapes = _nodes(converter, 'packed')
        assert len(shapes) == 2
        assert len({s['bsdf']['id'] for s in shapes}) == 2
    with converter.bound_scene() as loaded:
        assert loaded.shapes()
        for shape in shapes:
            params = ctx.data_get(shape['bsdf']['id'])['base_color']
            value = params['value'] if params['type'] == 'rgb' else params['color']
            linked = 'to_world' in shape and shape['to_world'].matrix[0, 3] > .5
            ob = other if linked else cube
            expected = {
                'Color': tuple(ob.color[:3]), 'Alpha': ob.color[3],
                'Location': tuple(ob.location), 'Object Index': ob.pass_index,
                'Material Index': mat.pass_index, 'Random': .9427134991 if linked else .313141942,
            }
            np.testing.assert_allclose(value, expected[channel], atol=1.e-6)


@pytest.mark.parametrize('channel', ['Camera', 'View Distance', 'View Z Depth', 'View Vector'])
def test_camera_depends_on_optical_pose(hsr_cuda_scene, tmp_path, channel):
    import mitsuba as mi
    import drjit as dr
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexCoord' if channel == 'Camera' else 'ShaderNodeCameraData')
    tree.links.new(node.outputs[channel], shader.inputs['Base Color'])
    scene.camera.location = (1., -2., 5.)
    scene.camera.scale = (2., 3., 4.)
    scene.camera.data.shift_x = .14
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    axis = Matrix.Rotation(1., 4, 'Y')
    converter.export_ctx.axis_mat = axis
    _export(exporter, tmp_path, converter=converter)
    field = mi.load_dict(_field(converter))
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(*tuple(axis @ Vector((4., 2., 1.))))
    expected = np.array([3., 4., 4.])
    distance = np.linalg.norm(expected)
    target = {'Camera': expected, 'View Distance': distance, 'View Z Depth': 4.,
              'View Vector': expected / distance}[channel]
    np.testing.assert_allclose(np.asarray(field.eval_3(si, True)).ravel(), target, atol=2.e-6)
    with converter.bound_scene() as loaded:
        assert loaded.shapes()


@pytest.mark.parametrize('kind', ['VECTOR', 'POINT', 'NORMAL'])
def test_vector_transform_on_an_actual_intersection(hsr_cuda_scene, tmp_path, kind):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeVectorTransform')
    node.vector_type, node.convert_from, node.convert_to = kind, 'OBJECT', 'CAMERA'
    node.inputs['Vector'].default_value = (.25, .5, .75)
    tree.links.new(node.outputs['Vector'], shader.inputs['Base Color'])
    obj = bpy.data.objects['Cube']
    obj.location = (1., 0., .25)
    obj.scale = (2., .5, 3.)
    converter = _export(exporter, tmp_path)
    field = mi.load_dict(_field(converter))
    with converter.bound_scene() as loaded:
        hit = loaded.ray_intersect(mi.Ray3f([1., 0., 6.], [0., 0., -1.]))
        assert bool(hit.is_valid()[0])
        n = np.array([.125, 1., -.25])
        expected = {'POINT': [1.5, .25, 3.5], 'VECTOR': [.5, .25, -2.25],
                    'NORMAL': n / np.linalg.norm(n)}[kind]
        np.testing.assert_allclose(np.asarray(field.eval_3(hit, True)).ravel(), expected, atol=2.e-6)


def test_multiple_exported_cameras_do_not_share_a_pose(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    extra = scene.camera.copy()
    extra.location.x += 4.
    scene.collection.objects.link(extra)
    node = mat.node_tree.nodes.new('ShaderNodeCameraData')
    mat.node_tree.links.new(node.outputs['View Vector'], shader.inputs['Base Color'])
    with pytest.raises(exporter.export_context.ExportLoss, match='one static placement'):
        _export(exporter, tmp_path, render=False)
    _export(exporter, tmp_path / 'active', render=True)
