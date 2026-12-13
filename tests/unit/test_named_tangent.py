"""A named normal map keeps independent shading UVs and mirrored chart signs."""

import importlib

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface


def _mapped(scene, *, quad=False):
    material, shader = _surface(scene)
    obj = bpy.data.objects['Cube']
    mesh = bpy.data.meshes.new('Panel')
    vertices = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    faces = [(0, 1, 2, 3)] if quad else [(0, 1, 2), (0, 2, 3)]
    mesh.from_pydata(vertices, [], faces)
    obj.data = mesh
    mesh.materials.append(material)
    obj.scale = (-1., 2., .5)
    uv = np.float32([vertices[i][:2] for face in faces for i in face])
    other = np.stack((uv[:, 1], 1 - uv[:, 0]), axis=1)
    if not quad:
        other[3:, 1] = uv[3:, 0]
    mesh.uv_layers.new(name='Frame A').uv.foreach_set('vector', uv.ravel())
    mesh.uv_layers.new(name='Frame.A').uv.foreach_set('vector', other.ravel())
    mesh.uv_layers['Frame A'].active_render = True
    mesh.update()
    node = material.node_tree.nodes.new('ShaderNodeNormalMap')
    node.uv_map = 'Frame.A'
    node.inputs['Color'].default_value = (.65, .7, .93, 1.)
    material.node_tree.links.new(node.outputs['Normal'], shader.inputs['Normal'])
    return obj, node


@pytest.mark.parametrize('render', [False, True])
@pytest.mark.parametrize('quad', [False, True])
@pytest.mark.parametrize('convention', ['OPENGL', 'DIRECTX'])
def test_mirrored_named_uv(hsr_cuda_scene, tmp_path, render, quad, convention):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    obj, node = _mapped(scene, quad=quad)
    node.convention = convention
    mesh = obj.data
    mesh.calc_tangents(uvmap=node.uv_map)
    mesh.calc_loop_triangles()
    probes = []
    for tri in mesh.loop_triangles:
        corners = [mesh.loops[k] for k in tri.loops]
        t = np.mean([loop.tangent[:] for loop in corners], axis=0)
        side = np.mean([loop.bitangent_sign for loop in corners])
        center = np.mean([mesh.vertices[i].co[:] for i in tri.vertices], axis=0)
        probes.append((center, t, side))
    mesh.free_tangents()
    if not quad:
        assert {v[2] for v in probes} == {1., -1.}
    converter = _export(exporter, tmp_path, render=render)
    assert not converter.export_ctx.accepted_losses
    assert mi.variant() == 'cuda_ad_rgb' and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    shape, = _nodes(converter, 'packed')
    material = converter.export_ctx.data_get(shape['bsdf']['id'])
    field = mi.load_dict(material['normalmap'])
    with converter.bound_scene() as loaded:
        scale = np.array(obj.scale)
        for center, t, side in probes:
            x, y, _ = center * scale
            ymap = .4 if convention == 'OPENGL' else -.4
            n = np.float64([0., 0., 1.])
            mapped = (.3 * t + ymap * side * np.cross(n, t) + .86 * n) / scale
            mapped /= np.linalg.norm(mapped)
            for face in (-1., 1.):
                ray = mi.Ray3f(mi.Point3f(float(x), float(y), face), mi.Vector3f(0., 0., -face))
                si = loaded.ray_intersect(ray)
                assert dr.all(si.is_valid())
                np.testing.assert_allclose(np.array(si.uv).ravel(), center[:2], atol=3e-6)
                decoded = mi.Vector3f(2. * field.eval_3(si, True) - 1.)
                decoded.z *= face
                np.testing.assert_allclose(np.array(si.to_world(decoded)).ravel(),
                                           face * mapped, atol=2e-5)


@pytest.mark.parametrize('reason', ['missing', 'collapsed', 'backend', 'fan'])
def test_named_tangent_guards(hsr_cuda_scene, tmp_path, mi_addon, monkeypatch, reason):
    exporter, scene = hsr_cuda_scene
    obj, node = _mapped(scene)
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    if reason == 'missing':
        node.uv_map = 'absent'
    elif reason == 'collapsed':
        obj.data.uv_layers[node.uv_map].uv.foreach_set('vector', np.zeros(12, np.float32))
        obj.data.update()
    elif reason == 'backend':
        fields = importlib.import_module(mi_addon + '.convert.export.materials.fields')
        available = fields.available
        monkeypatch.setattr(fields, 'available',
                            lambda key: key != 'blender_named_tangent' and available(key))
    else:
        converter.export_ctx.blender_triangulation = False
    with pytest.raises(exporter.export_context.ExportLoss, match='normal_uv_layer'):
        _export(exporter, tmp_path, converter=converter)


@pytest.mark.parametrize('mirror_uv', [False, True])
@pytest.mark.parametrize('scale_x', [-2., 2.])
def test_active_nonuniform_instances(hsr_cuda_scene, tmp_path, mirror_uv, scale_x):
    """A translated pair shares its frame while a unit-scale control stays ordinary."""
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    obj, node = _mapped(scene, quad=True)
    node.uv_map = ''
    mesh = obj.data
    chart = np.float32([(0, 1), (0, 0), (1, 0), (1, 1)])
    if mirror_uv:
        chart[:, 1] = 1 - chart[:, 1]
    mesh.uv_layers['Frame A'].uv.foreach_set('vector', chart.ravel())
    mesh.update()
    mesh.calc_tangents(uvmap='Frame A')
    t = np.array(mesh.loops[0].tangent)
    side = mesh.loops[0].bitangent_sign
    assert side == (-1. if mirror_uv else 1.)
    mesh.free_tangents()
    obj.scale = (scale_x, 1., .5)
    linked = obj.copy()
    linked.location.x = 4.
    scene.collection.objects.link(linked)
    control = obj.copy()
    control.location.x = 8.
    control.scale = (1., 1., 1.)
    scene.collection.objects.link(control)
    converter = _export(exporter, tmp_path)
    group, = _nodes(converter, 'shapegroup')
    assert len(_nodes(converter, 'instance')) == 2
    shared, = [v for v in group.values() if isinstance(v, dict) and v['type'] == 'packed']
    regular, = _nodes(converter, 'packed')
    field_spec = converter.export_ctx.data_get(shared['bsdf']['id'])['normalmap']
    unit_spec = converter.export_ctx.data_get(regular['bsdf']['id'])['normalmap']
    assert shared['bsdf']['id'] != regular['bsdf']['id']
    assert field_spec['normal']['type'] == 'blender_named_tangent'
    assert unit_spec['normal']['type'] == 'rgb'
    field, ordinary = mi.load_dict(field_spec), mi.load_dict(unit_spec)
    n = np.float32([0., 0., 1.])
    local = .3 * t + .4 * side * np.cross(n, t) + .86 * n
    with converter.bound_scene() as loaded:
        for placed, texture in ((obj, field), (linked, field), (control, ordinary)):
            x = placed.location.x + .25 * placed.scale.x
            ray = mi.Ray3f(mi.Point3f(x, .65, 1.), mi.Vector3f(0., 0., -1.))
            si = loaded.ray_intersect(ray)
            assert dr.all(si.is_valid())
            actual = dr.normalize(mi.Vector3f(2. * texture.eval_3(si, True) - 1.))
            expected = local / np.asarray(placed.scale)
            expected /= np.linalg.norm(expected)
            np.testing.assert_allclose(np.array(si.to_world(actual)).ravel(), expected, atol=2e-5)


def test_active_displacement_keeps_post_displacement_frame(hsr_cuda_scene, tmp_path):
    """An ordinary displace plugin cannot reuse a chart computed before its vertex move."""
    exporter, scene = hsr_cuda_scene
    obj, node = _mapped(scene, quad=True)
    node.uv_map = ''
    mat = obj.data.materials[0]
    mat.displacement_method = 'DISPLACEMENT'
    tree = mat.node_tree
    disp = tree.nodes.new('ShaderNodeDisplacement')
    disp.space = 'OBJECT'
    disp.inputs['Scale'].default_value = .01
    disp.inputs['Height'].default_value = 1.
    tree.links.new(disp.outputs['Displacement'], tree.get_output_node('CYCLES').inputs['Displacement'])
    converter = _export(exporter, tmp_path)
    assert len(_nodes(converter, 'displace')) == 1
    normal = converter.export_ctx.data_get('mat-Surface')['normalmap']
    assert normal['type'] == 'blender_tangent' and normal['normal']['type'] == 'rgb'
