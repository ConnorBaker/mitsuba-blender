"""Blender maps on the two sides of a thin surface."""

import importlib

import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _hit(side):
    import drjit as dr
    import mitsuba as mi
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    si.wi = mi.Vector3f(0., 0., side)
    return si


@pytest.mark.parametrize('convention', ['OPENGL', 'DIRECTX'])
@pytest.mark.parametrize('fallback', [False, True])
def test_tangent_base_and_coat(hsr_cuda_scene, mi_addon, monkeypatch, tmp_path,
                              convention, fallback):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    normal = tree.nodes.new('ShaderNodeNormalMap')
    normal.convention = convention
    normal.inputs['Color'].default_value = (.5, .8, .9, 1.)
    shader.inputs['Coat Weight'].default_value = .5
    tree.links.new(normal.outputs['Normal'], shader.inputs['Normal'])
    tree.links.new(normal.outputs['Normal'], shader.inputs['Coat Normal'])
    if fallback:
        fields = importlib.import_module(mi_addon + '.convert.export.materials.fields')
        available = fields.available
        monkeypatch.setattr(fields, 'available',
                            lambda key: key != 'blender_tangent' and available(key))
    bsdf = _export(exporter, tmp_path).export_ctx.data_get('mat-Surface')
    for key in ('normalmap', 'clearcoat_normalmap'):
        assert bsdf[key]['type'] == ('math' if fallback else 'blender_tangent')
        value = mi.load_dict(bsdf[key])
        for side in (-1., 1.):
            encoded = value.eval_3(_hit(side), True)
            y = side * (.6 if convention == 'OPENGL' else -.6)
            dr.assert_allclose(2. * encoded - 1., mi.Vector3f(0., y, .8), atol=2e-6)


@pytest.mark.parametrize('kind', ['bump', 'add'])
def test_nested_tangent_correction(hsr_cuda_scene, tmp_path, kind):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    normal = tree.nodes.new('ShaderNodeNormalMap')
    normal.inputs['Color'].default_value = (.8, .5, .9, 1.)
    if kind == 'bump':
        node = tree.nodes.new('ShaderNodeBump')
        tree.links.new(normal.outputs['Normal'], node.inputs['Normal'])
        position = tree.nodes.new('ShaderNodeNewGeometry')
        tree.links.new(position.outputs['Position'], node.inputs['Height'])
        node.inputs['Strength'].default_value = 0.
    else:
        node = tree.nodes.new('ShaderNodeVectorMath')
        node.operation = 'ADD'
        geometry = tree.nodes.new('ShaderNodeNewGeometry')
        tree.links.new(geometry.outputs['Normal'], node.inputs[0])
        tree.links.new(normal.outputs['Normal'], node.inputs[1])
    tree.links.new(node.outputs[0], shader.inputs['Normal'])
    bsdf = _export(exporter, tmp_path).export_ctx.data_get('mat-Surface')
    field = mi.load_dict(bsdf['normalmap'])
    for side in (-1., 1.):
        actual = 2. * field.eval_3(_hit(side), True) - 1.
        z = 1.8 if kind == 'add' else .8
        dr.assert_allclose(actual, dr.normalize(mi.Vector3f(.6 * side, 0., z)), atol=3e-6)


@pytest.mark.parametrize('space', ['OBJECT', 'BLENDER_OBJECT', 'WORLD', 'BLENDER_WORLD'])
@pytest.mark.parametrize('convention', ['OPENGL', 'DIRECTX'])
def test_absolute_normal_spaces(hsr_cuda_scene, tmp_path, space, convention):
    import bpy
    import drjit as dr
    import mitsuba as mi
    from mathutils import Matrix, Vector
    from test_hsr_render_features import _nodes

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    cube = bpy.data.objects['Cube']
    cube.scale = (2., .75, .5)
    cube.rotation_euler = (.4, -.1, .3)
    if space.endswith('OBJECT'):
        other = cube.copy()
        other.scale = (.5, 1.25, 1.)
        other.rotation_euler = (.2, .3, .15)
        other.location = (2., 0., 0.)
        scene.collection.objects.link(other)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeNormalMap')
    node.space = space
    node.convention = convention
    node.uv_map = 'unused_here'
    node.inputs['Color'].default_value = (.7, .9, .8, 1.)
    node.inputs['Strength'].default_value = .6
    shader.inputs['Coat Weight'].default_value = .25
    for socket in ('Normal', 'Coat Normal'):
        tree.links.new(node.outputs['Normal'], shader.inputs[socket])

    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    axis = Matrix.Rotation(.45, 4, 'X')
    converter.export_ctx.axis_mat = axis
    _export(exporter, tmp_path, converter=converter)
    shapes = _nodes(converter, 'packed')
    assert not converter.export_ctx.accepted_losses
    assert len(shapes) == len({s['bsdf']['id'] for s in shapes}) == (
        2 if space.endswith('OBJECT') else 1)
    with converter.bound_scene() as loaded:
        assert loaded.shapes()
        for shape in shapes:
            mat = converter.export_ctx.data_get(shape['bsdf']['id'])
            transform = axis
            if space.endswith('OBJECT'):
                ob = other if shape['to_world'].matrix[0, 3] > 1. else cube
                transform = axis @ ob.matrix_world
            v = Vector((.4, -.8 if convention == 'DIRECTX' else .8, .6))
            if space.startswith('BLENDER_'):
                v.y, v.z = -v.y, -v.z
            v = (transform.to_3x3().inverted().transposed() @ v).normalized()
            v = Vector((0., 0., 1.)).lerp(v, .6).normalized()
            for key in ('normalmap', 'clearcoat_normalmap'):
                assert mat[key]['type'] == 'blender_absolute_normal'
                field = mi.load_dict(mat[key])
                for side in (-1., 1.):
                    actual = 2. * field.eval_3(_hit(side), True) - 1.
                    expected = mi.Vector3f(side * v.x, side * v.y, v.z)
                    dr.assert_allclose(actual, expected, atol=3.e-6)


def test_world_z_is_not_a_neutral_tangent(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeNormalMap')
    node.space = 'WORLD'
    node.inputs['Color'].default_value = (.5, .5, 1., 1.)
    tree.links.new(node.outputs['Normal'], shader.inputs['Normal'])
    bsdf = _export(exporter, tmp_path).export_ctx.data_get('mat-Surface')
    field = mi.load_dict(bsdf['normalmap'])
    si = _hit(1.)
    si.n = mi.Normal3f(.6, 0., .8)
    si.sh_frame = mi.Frame3f(si.n)
    actual = si.to_world(mi.Vector3f(2. * field.eval_3(si, True) - 1.))
    dr.assert_allclose(actual, mi.Vector3f(0., 0., 1.), atol=2.e-6)
