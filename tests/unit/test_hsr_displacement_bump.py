"""Blender Bump Only material output with paired CUDA fields."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _f12, _nodes
from test_hsr_surfaces import _surface


def _mapped(scene, space='OBJECT', kind='ShaderNodeBsdfPrincipled'):
    material, shader = _surface(scene, kind)
    material.displacement_method = 'BUMP'
    tree = material.node_tree
    position = tree.nodes.new('ShaderNodeNewGeometry')
    mapping = tree.nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (2., 1., 1.)
    mapping.inputs['Location'].default_value = (-.1, 0., 0.)
    component = tree.nodes.new('ShaderNodeSeparateXYZ')
    disp = tree.nodes.new('ShaderNodeDisplacement')
    disp.space = space
    disp.inputs['Midlevel'].default_value = .25
    disp.inputs['Scale'].default_value = .125
    tree.links.new(position.outputs['Position'], mapping.inputs['Vector'])
    tree.links.new(mapping.outputs['Vector'], component.inputs['Vector'])
    tree.links.new(component.outputs['X'], disp.inputs['Height'])
    tree.links.new(disp.outputs['Displacement'], tree.nodes['Material Output'].inputs['Displacement'])
    return material, shader, disp


def _normal(bump, slope):
    import drjit as dr
    import mitsuba as mi

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, 1)
    si.dp_du = mi.Vector3f(1, 0, 0)
    si.dp_dv = mi.Vector3f(0, 1, 0)
    si.p = mi.Point3f(.25, .35, 0)
    field = mi.load_dict({**bump, 'uv_step': .125})
    result = si.to_world(mi.Vector3f(2. * field.eval_3(si, True) - 1.))
    dr.assert_allclose(result, dr.normalize(mi.Vector3f(-slope, 0., 1.)), atol=4e-5)


@pytest.mark.parametrize('kind', ['ShaderNodeBsdfPrincipled', 'ShaderNodeBsdfDiffuse'])
@pytest.mark.parametrize('space', ['OBJECT', 'WORLD'])
@pytest.mark.parametrize('render', [True, False])
def test_scaled_placements(hsr_cuda_scene, tmp_path, kind, space, render):
    exporter, scene = hsr_cuda_scene
    _mapped(scene, space, kind)
    cube = bpy.data.objects['Cube']
    cube.scale.z = 3.
    other = cube.copy()
    other.data = cube.data.copy()
    other.location.x += 4.
    other.scale.z = .5
    scene.collection.objects.link(other)
    converter = _export(exporter, tmp_path, render=render)
    ctx = converter.export_ctx
    assert not _nodes(converter, 'displace')
    shapes = _nodes(converter, 'packed')
    ids = {s['bsdf']['id'] for s in shapes}
    assert len(shapes) == 2
    assert len(ids) == (2 if space == 'OBJECT' else 1)
    for shape in shapes:
        bsdf = ctx.data_get(shape['bsdf']['id'])
        bump = bsdf['bump_reference']
        assert bump['displacement_space'] == space.lower()
        assert bump['displacement_scale'] == .125 and bump['midlevel'] == .25
        scale = float(shape['to_world'].matrix[2, 2]) if space == 'OBJECT' else 1.
        _normal(bump, .25 * scale)
    assert 'to_world' not in ctx.data_get('mat-Surface')['bump_reference']
    assert ctx.automatic_bump is None
    with converter.bound_scene() as scene_mi:
        assert len(scene_mi.shapes()) >= 2


def test_linked_objects_bind_independent_bump_slopes(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    _mapped(scene)
    cube = bpy.data.objects['Cube']
    cube.scale.z = 3.
    other = cube.copy()
    other.scale.z = .5
    other.location.x = 4.
    scene.collection.objects.link(other)
    converter = _export(exporter, tmp_path)
    shapes = _nodes(converter, 'packed')
    assert len(shapes) == 2 and not _nodes(converter, 'shapegroup')
    assert len({s['bsdf']['id'] for s in shapes}) == 2
    for shape in shapes:
        bump = converter.export_ctx.data_get(shape['bsdf']['id'])['bump_reference']
        _normal(bump, .25 * float(shape['to_world'].matrix[2, 2]))
    with converter.bound_scene() as loaded:
        assert loaded.shapes()


@pytest.mark.parametrize('direction,slope', [('vector', -.5), ('map', .25 / 2.**.5),
                                              ('geometry', .25)])
def test_linked_displacement_direction(hsr_cuda_scene, tmp_path, direction, slope):
    exporter, scene = hsr_cuda_scene
    mat, _, disp = _mapped(scene, 'WORLD')
    tree = mat.node_tree
    if direction == 'vector':
        source = tree.nodes.new('ShaderNodeCombineXYZ')
        source.inputs['Z'].default_value = -2.
        output = source.outputs['Vector']
    elif direction == 'map':
        source = tree.nodes.new('ShaderNodeNormalMap')
        source.inputs['Color'].default_value = (1., .5, 1., 1.)
        output = source.outputs['Normal']
    else:
        output = tree.nodes.new('ShaderNodeNewGeometry').outputs['Normal']
    tree.links.new(output, disp.inputs['Normal'])
    converter = _export(exporter, tmp_path)
    _normal(converter.export_ctx.data_get('mat-Surface')['bump_reference'], slope)


def test_explicit_bump_and_tangent_override(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    mat, shader, disp = _mapped(scene, 'WORLD')
    tree = mat.node_tree
    bump = tree.nodes.new('ShaderNodeBump')
    tree.links.new(disp.inputs['Height'].links[0].from_socket, bump.inputs['Height'])
    tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    shader.inputs['Coat Weight'].default_value = .2
    mapped = tree.nodes.new('ShaderNodeNormalMap')
    mapped.inputs['Color'].default_value = (.5, .5, 1., 1.)
    tree.links.new(mapped.outputs['Normal'], shader.inputs['Coat Normal'])
    converter = _export(exporter, tmp_path)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    child = bsdf['normalmap']['normal']
    assert child['displacement_space'] == 'world'
    assert bsdf['clearcoat_normalmap']['normal']['value'] == pytest.approx([.5, .5, 1.])
    assert mi.load_dict(bsdf) is not None


def test_mapped_image_f12(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, _, disp = _mapped(scene)
    tree = mat.node_tree
    image = bpy.data.images.new('Scalar bump', width=8, height=8, alpha=True, float_buffer=True)
    image.colorspace_settings.interop_id = 'data'
    pixels = np.ones((8, 8, 4), np.float32)
    pixels[:, :, :3] = np.arange(8)[None, :, None] / 7.
    image.pixels.foreach_set(pixels.ravel())
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = image
    coords = tree.nodes.new('ShaderNodeTexCoord')
    mapping = tree.nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (2., 1., 1.)
    tree.links.new(coords.outputs['UV'], mapping.inputs['Vector'])
    tree.links.new(mapping.outputs['Vector'], tex.inputs['Vector'])
    tree.links.new(tex.outputs['Color'], disp.inputs['Height'])
    converter = _export(exporter, tmp_path)
    shape, = _nodes(converter, 'packed')
    bsdf = converter.export_ctx.data_get(shape['bsdf']['id'])
    height = bsdf['bump_reference']['height']
    assert height['expr'] == 'luminance(in[0])'
    assert len(list((tmp_path / 'textures').iterdir())) == 1
    names = {image.name for image in bpy.data.images}
    result = _f12(scene, tmp_path / 'bump.exr')
    assert np.isfinite(result).all() and result.max() > 0
    assert names == {image.name for image in bpy.data.images}


@pytest.mark.parametrize('reason', ['generic', 'vector', 'nested'])
def test_inexact_paths_report_material(hsr_cuda_scene, tmp_path, reason):
    exporter, scene = hsr_cuda_scene
    mat, _, disp = _mapped(scene)
    tree = mat.node_tree
    if reason == 'generic':
        scene.mitsuba.use_cycles_surface = False
    elif reason == 'vector':
        vector = tree.nodes.new('ShaderNodeVectorDisplacement')
        tree.links.new(vector.outputs[0], tree.nodes['Material Output'].inputs['Displacement'])
    else:
        bump = tree.nodes.new('ShaderNodeBump')
        tree.links.new(bump.outputs['Normal'], disp.inputs['Normal'])
    with pytest.raises(exporter.export_context.ExportLoss) as loss:
        _export(exporter, tmp_path)
    assert loss.value.key == 'displacement_bump/Surface'
