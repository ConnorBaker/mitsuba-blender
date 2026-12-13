"""Check actual Blender node graphs, loaded Mitsuba media and GPU transport."""
from importlib import import_module
import math
import os

import bpy
import numpy as np
import pytest


@pytest.fixture
def fog(hsr_cuda_scene, mi_addon):
    exporter, scene = hsr_cuda_scene
    compat = import_module(mi_addon + '.compat')
    cube = bpy.data.objects['Cube']
    bpy.data.objects['Light'].hide_render = True
    cube.data.materials.clear()
    scene.camera.data.type = 'ORTHO'
    scene.camera.data.ortho_scale = 0.4
    scene.render.resolution_x = scene.render.resolution_y = 20
    background = compat.ensure_node_tree(scene.world).nodes.get('Background')
    background.inputs['Color'].default_value = (1., 1., 1., 1.)
    background.inputs['Strength'].default_value = 1.
    return exporter, scene, compat, cube


def _volume(compat, cube, kind='Absorption', *, density=0.5):
    mat = bpy.data.materials.new('Medium')
    tree = compat.ensure_node_tree(mat)
    tree.nodes.clear()
    node = tree.nodes.new('ShaderNodeVolume' + kind)
    if 'Density' in node.inputs:
        node.inputs['Density'].default_value = density
        node.inputs['Color'].default_value = (0., 0., 0., 1.)
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(node.outputs[0], out.inputs['Volume'])
    cube.data.materials.append(mat)
    return node


def _export(fog, path, *, cycles=False):
    exporter, scene, _, _ = fog
    scene.render.engine = 'CYCLES' if cycles else 'MITSUBA'
    if not cycles:
        scene.mitsuba.use_cycles_path = False
        scene.mitsuba.active_integrator = 'volpath'
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    converter.set_path(str(path / 'fog.xml'))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter


def _one(converter, *kinds):
    entry, = [e for e in converter.export_ctx.scene_data.values()
              if isinstance(e, dict) and e.get('type') in kinds]
    return entry


@pytest.mark.parametrize('inside', [False, True])
def test_absorbing_slab(fog, tmp_path, inside):
    import mitsuba as mi
    _, scene, compat, cube = fog
    _volume(compat, cube)
    if inside:
        scene.camera.location.z = 0.
    converter = _export(fog, tmp_path)
    medium = _one(converter, 'homogeneous')
    assert medium['scale'] == 0.5 and medium['albedo'] == 0.
    camera = _one(converter, 'orthographic')
    assert ('medium' in camera) == inside
    loaded = converter.dict_to_scene()
    assert mi.variant() == 'cuda_ad_rgb'
    assert (loaded.sensors()[0].get_medium() is not None) == inside
    # The nearest wall is at z=1 for a camera outside. An interior
    # orthographic camera starts at its near clip, not its origin.
    distance = 1. - scene.camera.data.clip_start if inside else 2.
    rgb = np.asarray(mi.render(loaded, spp=512, seed=100))
    assert np.isfinite(rgb).all()
    np.testing.assert_allclose(rgb[..., :3].mean((0, 1)), math.exp(-0.5 * distance), atol=0.012)


def test_world_and_local_media(fog, tmp_path):
    _, scene, compat, cube = fog
    _volume(compat, cube)
    tree = compat.ensure_node_tree(scene.world)
    fog_node = tree.nodes.new('ShaderNodeVolumeScatter')
    fog_node.inputs['Density'].default_value = 0.125
    fog_node.inputs['Color'].default_value = (1., 1., 1., 1.)
    fog_node.inputs['Anisotropy'].default_value = 0.6
    tree.links.new(fog_node.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path)
    nodes = converter.export_ctx.scene_data
    boundary, = [e for e in nodes.values() if isinstance(e, dict) and 'interior' in e]
    local = nodes[boundary['interior']['id']]
    air = nodes[boundary['exterior']['id']]
    assert local['scale'] == .5 and air['scale'] == .125
    assert air['phase'] == {'type': 'hg', 'g': pytest.approx(0.6)}
    assert _one(converter, 'orthographic')['medium'] == boundary['exterior']
    assert converter.dict_to_scene().sensors()[0].get_medium() is not None


@pytest.mark.parametrize('kind', ['Principled', 'Coefficients', 'Scatter'])
def test_cycles_coefficients(fog, tmp_path, kind):
    _, scene, compat, cube = fog
    node = _volume(compat, cube, kind, density=2.)
    scene.cycles.volume_bounces = 0
    scene.cycles.max_bounces = 4
    if kind == 'Principled':
        node.inputs['Color'].default_value = (0.25, 0.25, 0.25, 1.)
        node.inputs['Absorption Color'].default_value = (0.25, 0.25, 0.25, 1.)
        expected = 2. * (0.25 + 0.75 * (1. - math.sqrt(0.25)))
        albedo = 0.5 / expected
    elif kind == 'Coefficients':
        node.inputs['Scatter Coefficients'].default_value = (0.5,) * 3
        node.inputs['Absorption Coefficients'].default_value = (2.,) * 3
        expected, albedo = 2.5, 0.2
    else:
        node.phase = 'RAYLEIGH'
        node.inputs['Color'].default_value = (0.375,) * 3 + (1.,)
        expected, albedo = 0.75, 1.
    converter = _export(fog, tmp_path, cycles=True)
    params = _one(converter, 'volpath')
    assert params['volume_max_depth'] == 0 and params['max_depth'] == 6
    assert params['cycles_lobe_limits']
    medium = _one(converter, 'homogeneous')
    assert medium['scale'] == pytest.approx(expected)
    assert medium['albedo'] == pytest.approx(albedo)
    if kind == 'Scatter':
        assert medium['phase'] == {'type': 'rayleigh'}
    if os.environ.get('MI_VOLPATH_CONTROLS'):
        converter.dict_to_scene()


def test_zero_and_layer_disable(fog, tmp_path):
    _, _, compat, cube = fog
    node = _volume(compat, cube, density=0.)
    for i in range(2):
        converter = _export(fog, tmp_path / str(i), cycles=True)
        _one(converter, 'path')
        _one(converter, 'null')
        assert not converter.export_ctx.volumes_enabled
        node.inputs['Density'].default_value = 1.
        bpy.context.view_layer.use_volumes = False


@pytest.mark.parametrize('case,reason', [
    ('emission', 'emission'), ('open', 'closed'),
    ('reversed', 'outward'), ('overlap', 'overlap')])
def test_refuse_unrepresented_physics(fog, tmp_path, case, reason):
    import bmesh
    _, scene, compat, cube = fog
    node = _volume(compat, cube, 'Principled')
    if case == 'emission':
        node.inputs['Emission Strength'].default_value = 0.2
    elif case == 'overlap':
        other = cube.copy()
        scene.collection.objects.link(other)
        other.location.x += 0.75
    else:
        bm = bmesh.new()
        bm.from_mesh(cube.data)
        if case == 'open':
            bm.faces.ensure_lookup_table()
            bm.faces.remove(bm.faces[0])
        else:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(cube.data)
        bm.free()
    with pytest.raises(Exception, match=reason):
        _export(fog, tmp_path, cycles=True)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('space', ['OBJECT', 'WORLD'])
def test_openvdb_transform_sample_and_load(fog, tmp_path, space):
    import mitsuba as mi
    _, scene, compat, cube = fog
    cube.hide_render = True
    data = bpy.data.volumes.new('Smoke')
    data.filepath = os.environ['MI_VDB_FIXTURE']
    obj = bpy.data.objects.new('Smoke', data)
    scene.collection.objects.link(obj)
    obj.scale = (2., 2., 2.)
    obj.location = (1., 0., 1.)
    data.render.space = space
    node = _volume(compat, obj, 'Principled', density=3.)
    node.inputs['Density Attribute'].default_value = 'density'
    converter = _export(fog, tmp_path)
    medium = _one(converter, 'heterogeneous')
    assert medium['scale'] == pytest.approx(3. if space == 'OBJECT' else 6.)
    grid = medium['sigma_t']
    values = np.array(mi.VolumeGrid(str(tmp_path / grid['filename'])))
    np.testing.assert_allclose(values.reshape(3, 3, 5)[1, 1], (0, .125, 0, 1, 0))
    ctx = converter.export_ctx
    for i, y in ((1, -2.5), (3, -2.0)):
        coord = [(i + .5) / 5, .5, .5, 1.]
        actual = np.array(grid['to_world'].matrix) @ coord
        expected = np.array(ctx.axis_mat) @ np.array([5.5, y * 2., 2.5, 1.])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert len(converter.dict_to_scene().shapes()) == 1
    converter.dict_to_xml(str(tmp_path / 'fog.xml'))
    assert len(mi.load_file(str(tmp_path / 'fog.xml')).shapes()) == 1
