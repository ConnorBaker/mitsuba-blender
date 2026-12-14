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
    assert local['scale'] == .625 and air['scale'] == .125
    assert local['albedo'] == pytest.approx(.2) and air['albedo'] == 1.
    assert local['phase'] == air['phase']
    assert air['phase'] == {'type': 'hg', 'g': pytest.approx(0.6)}
    assert _one(converter, 'orthographic')['medium'] == boundary['exterior']
    assert converter.dict_to_scene().sensors()[0].get_medium() is not None


def _world_coefficients(fog, *, absorption=(0.,) * 3, scatter=(0.,) * 3, source=(0.,) * 3):
    _, scene, compat, _ = fog
    tree = compat.ensure_node_tree(scene.world)
    node = tree.nodes.new('ShaderNodeVolumeCoefficients')
    node.inputs['Absorption Coefficients'].default_value = list(absorption)
    node.inputs['Scatter Coefficients'].default_value = list(scatter)
    node.inputs['Emission Coefficients'].default_value = list(source)
    tree.links.new(node.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    return node


def test_world_phase_weights(fog, tmp_path):
    import mitsuba as mi
    _, scene, compat, cube = fog
    local = _volume(compat, cube, 'Scatter', density=.75)
    local.inputs['Color'].default_value = (1., 0., .5, 1.)
    local.phase = 'RAYLEIGH'
    air = _world_coefficients(fog, scatter=(.25, 0., .125))
    air.inputs['Anisotropy'].default_value = .6
    converter = _export(fog, tmp_path)
    nodes = converter.export_ctx.scene_data
    boundary, = [e for e in nodes.values() if isinstance(e, dict) and 'interior' in e]
    phase = nodes[boundary['interior']['id']]['phase']
    assert phase == {'type': 'blendphase', 'weight': .25, 'phase1': {'type': 'rayleigh'},
                     'phase2': {'type': 'hg', 'g': pytest.approx(.6)}}
    loaded = converter.dict_to_scene()
    xml = tmp_path / 'air.xml'
    converter.dict_to_xml(str(xml))
    for target in (loaded, mi.load_file(str(xml))):
        medium = target.shapes()[0].interior_medium()
        sample = mi.MediumInteraction3f()
        sample.wi = mi.Vector3f(0, 0, 1)
        # Perpendicular directions avoid any incident cosine sign convention.
        expected = .75 * 3. / (16. * math.pi) + .25 * .64 / (4. * math.pi * 1.36 ** 1.5)
        value, pdf = medium.phase_function().eval_pdf(
            mi.PhaseFunctionContext(), sample, mi.Vector3f(1, 0, 0))
        np.testing.assert_allclose(np.asarray(value), expected, atol=2e-6)
        np.testing.assert_allclose(np.asarray(pdf), expected, atol=2e-6)
    # Neither a scalar blend nor a mean RGB weight represents this case.
    air.inputs['Scatter Coefficients'].default_value = (.25, 0., .25)
    with pytest.raises(Exception, match='RGB-dependent weights'):
        _export(fog, tmp_path / 'spectral')


@pytest.mark.parametrize('field', [False, True])
@pytest.mark.parametrize('operation', ['Add', 'Mix'])
def test_closure_phase_weights(fog, tmp_path, field, operation):
    """The second lobe's probability includes both closure and scattering weights."""
    import mitsuba as mi
    _, _, compat, cube = fog
    if field and 'MI_VDB_FIXTURE' not in os.environ:
        pytest.skip('requires tools/openvdb fixture')
    if field:
        original = _grid(fog, 'WORLD')
        tree = original.id_data
        tree.nodes.remove(original)
        left = tree.nodes.new('ShaderNodeVolumeScatter')
        info = tree.nodes.new('ShaderNodeVolumeInfo')
    else:
        left = _volume(compat, cube, 'Scatter')
        tree = left.id_data
    right = tree.nodes.new('ShaderNodeVolumeScatter')
    for node, color in ((left, (1., 0., .5)), (right, (.5, 0., .25))):
        node.inputs['Color'].default_value = (*color, 1.)
        if field:
            tree.links.new(info.outputs['Density'], node.inputs['Density'])
        else:
            node.inputs['Density'].default_value = .5
    left.phase = 'RAYLEIGH'
    right.inputs['Anisotropy'].default_value = .6
    combined = tree.nodes.new('ShaderNode' + operation + 'Shader')
    if operation == 'Mix':
        combined.inputs[0].default_value = .25
    tree.links.new(left.outputs[0], combined.inputs[-2])
    tree.links.new(right.outputs[0], combined.inputs[-1])
    tree.links.new(combined.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path)
    p = 1. / (7. if operation == 'Mix' else 3.)
    medium = _one(converter, 'heterogeneous' if field else 'homogeneous')
    assert medium['phase'] == {
        'type': 'blendphase', 'weight': pytest.approx(p),
        'phase1': {'type': 'rayleigh'}, 'phase2': {'type': 'hg', 'g': pytest.approx(.6)}}
    loaded = converter.dict_to_scene()
    xml = tmp_path / 'phase.xml'
    converter.dict_to_xml(str(xml))
    for target in (loaded, mi.load_file(str(xml))):
        m = target.shapes()[0].interior_medium()
        sample = mi.MediumInteraction3f()
        sample.wi = mi.Vector3f(0., 0., 1.)
        expected = (1.-p)*3./(16.*math.pi) + p*.64/(4.*math.pi*1.36**1.5)
        value, pdf = m.phase_function().eval_pdf(
            mi.PhaseFunctionContext(), sample, mi.Vector3f(1., 0., 0.))
        np.testing.assert_allclose(np.asarray(value), expected, atol=2e-6)
        np.testing.assert_allclose(np.asarray(pdf), expected, atol=2e-6)
    right.inputs['Color'].default_value = (.5, 0., .5, 1.)
    with pytest.raises(Exception, match='RGB-dependent weights'):
        _export(fog, tmp_path / 'spectral')
    if field:
        right.inputs['Color'].default_value = (.5, 0., .25, 1.)
        tree.links.new(info.outputs['Flame'], right.inputs['Density'])
        with pytest.raises(Exception, match='spatial phase weights'):
            _export(fog, tmp_path / 'spatial')


def test_world_and_local_sources(fog, tmp_path):
    import mitsuba as mi
    assert mi.variant() == 'cuda_ad_rgb'
    _, scene, compat, cube = fog
    scene.camera.location.z = 0.
    local = _volume(compat, cube, 'Coefficients')
    local.inputs['Absorption Coefficients'].default_value = (.5,) * 3
    local.inputs['Scatter Coefficients'].default_value = (0.,) * 3
    local.inputs['Emission Coefficients'].default_value = (.125, 0., .5)
    # Infinite exterior radiance is exactly E / sigma_a in each channel.
    air = _world_coefficients(fog, absorption=(.25,) * 3, source=(.25, .5, .125))
    converter = _export(fog, tmp_path)
    nodes = converter.export_ctx.scene_data
    boundary, = [e for e in nodes.values() if isinstance(e, dict) and 'interior' in e]
    assert _one(converter, 'orthographic')['medium'] == boundary['interior']
    distance = 1. - scene.camera.data.clip_start
    t = math.exp(-.75 * distance)
    expected = t * np.array([1., 2., .5]) + (1. - t) * np.array([.375, .5, .625]) / .75
    image = np.asarray(mi.render(converter.dict_to_scene(), spp=512, seed=7824))
    assert np.isfinite(image).all()
    np.testing.assert_allclose(image[..., :3].mean((0, 1)), expected, atol=.014)
    # Infinite conservative scattering cannot dissipate a uniform source.
    air.inputs['Absorption Coefficients'].default_value = (.25, 0., .25)
    air.inputs['Scatter Coefficients'].default_value = (0., .5, 0.)
    with pytest.raises(Exception, match='absorptive extinction'):
        _export(fog, tmp_path / 'divergent')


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
    ('temperature', 'temperature field'), ('open', 'closed'),
    ('reversed', 'outward'), ('overlap', 'overlap')])
def test_refuse_unrepresented_physics(fog, tmp_path, case, reason):
    import bmesh
    _, scene, compat, cube = fog
    node = _volume(compat, cube, 'Principled')
    if case == 'temperature':
        node.inputs['Blackbody Intensity'].default_value = 1.
        node.inputs['Temperature Attribute'].default_value = 'custom_heat'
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


@pytest.mark.parametrize('kind,density', [
    ('Principled', 0.), ('Principled', .5), ('Coefficients', .5),
    ('Emission', 0.), ('Mix', .5)])
def test_emitting_slab(fog, tmp_path, kind, density):
    import mitsuba as mi
    _, scene, compat, cube = fog
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.
    radiance = np.array([3., .75, 1.5])
    if kind == 'Principled':
        node = _volume(compat, cube, kind, density=density)
        node.inputs['Absorption Color'].default_value = (0., 0., 0., 1.)
        node.inputs['Emission Strength'].default_value = 3.
        node.inputs['Emission Color'].default_value = (1., .25, .5, 1.)
    elif kind == 'Coefficients':
        node = _volume(compat, cube, kind)
        node.inputs['Scatter Coefficients'].default_value = (0.,) * 3
        node.inputs['Absorption Coefficients'].default_value = (density,) * 3
        node.inputs['Emission Coefficients'].default_value = tuple(radiance)
    else:
        absorb = _volume(compat, cube, density=1.)
        tree = absorb.id_data
        output = tree.get_output_node('CYCLES').inputs['Volume']
        node = tree.nodes.new('ShaderNodeEmission')
        node.inputs['Strength'].default_value = 3.
        node.inputs['Color'].default_value = (1., .25, .5, 1.)
        if kind == 'Mix':
            mix = tree.nodes.new('ShaderNodeMixShader')
            mix.inputs[0].default_value = .5
            tree.links.new(absorb.outputs[0], mix.inputs[1])
            tree.links.new(node.outputs[0], mix.inputs[2])
            radiance *= .5
            node = mix
        tree.links.new(node.outputs[0], output)
    if not hasattr(mi.Medium, 'has_emission'):
        with pytest.raises(Exception, match='paired renderer'):
            _export(fog, tmp_path, cycles=True)
        return
    converter = _export(fog, tmp_path, cycles=True)
    medium = _one(converter, 'homogeneous')
    assert medium['emission_scale'] == pytest.approx(radiance.max())
    expected = radiance * (-math.expm1(-2. * density) / density if density else 2.)
    loaded = converter.dict_to_scene()
    converter.dict_to_xml(str(tmp_path / 'fog.xml'))
    for index, scene in enumerate((loaded, mi.load_file(str(tmp_path / 'fog.xml')))):
        rgb = np.asarray(mi.render(scene, spp=32, seed=17 + index))
        assert np.isfinite(rgb).all()
        np.testing.assert_allclose(rgb[..., :3].mean((0, 1)), expected, rtol=5e-4)


def test_emission_blackbody(fog, tmp_path):
    import mitsuba as mi
    _, scene, compat, cube = fog
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.
    node = _volume(compat, cube, 'Principled', density=0.)
    node.inputs['Blackbody Intensity'].default_value = .5
    node.inputs['Temperature'].default_value = 3000.
    node.inputs['Temperature Attribute'].default_value = ''
    node.inputs['Blackbody Tint'].default_value = (1., .5, .25, 1.)
    if not hasattr(mi.Medium, 'has_emission'):
        with pytest.raises(Exception, match='paired renderer'):
            _export(fog, tmp_path)
        return
    converter = _export(fog, tmp_path)
    # Compare against Blender's native blackbody conversion at 3000 K.
    light = bpy.data.lights.new('Temperature reference', 'POINT')
    try:
        # rna_Light_temperature_color_get returns white when disabled.
        light.use_temperature = True
        light.temperature = 3000.
        color = np.array(light.temperature_color)
        assert color[0] > color[1] > color[2] > 0.
    finally:
        bpy.data.lights.remove(light)
    scale = 5.670373e-14 / math.pi * (.5 + .5 * 3000. ** 4)
    expected = 2. * scale * color * np.array([1., .5, .25])
    rgb = np.asarray(mi.render(converter.dict_to_scene(), spp=16, seed=13))
    np.testing.assert_allclose(rgb[..., :3].mean((0, 1)), expected, rtol=8e-4)


def test_refuse_divergent_world(fog, tmp_path):
    _, scene, compat, cube = fog
    cube.hide_render = True
    tree = compat.ensure_node_tree(scene.world)
    node = tree.nodes.new('ShaderNodeEmission')
    tree.links.new(node.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    with pytest.raises(Exception, match='extinction|paired renderer'):
        _export(fog, tmp_path)


def _grid(fog, space):
    _, scene, compat, cube = fog
    cube.hide_render = True
    data = bpy.data.volumes.new('Smoke')
    data.filepath = os.environ['MI_VDB_FIXTURE']
    obj = bpy.data.objects.new('Smoke', data)
    scene.collection.objects.link(obj)
    obj.scale = (2., 2., 2.)
    obj.location = (1., 0., 1.)
    data.render.space = space
    # Coefficient tests use the authored voxels. Quantization and topology
    # clipping have their own controls below.
    data.render.precision = 'FULL'
    data.render.clipping = 0.
    node = _volume(compat, obj, 'Principled', density=3.)
    node.inputs['Density Attribute'].default_value = 'density'
    return node


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_stale_viewport_interpolation(fog, tmp_path):
    exporter, scene, _, _ = fog
    _grid(fog, 'WORLD')
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    mat = obj.material_slots[0].material
    assert _one(_export(fog, tmp_path / 'linear', cycles=True),
                'heterogeneous')['sigma_t']['filter_type'] == 'trilinear'

    mat.cycles.volume_interpolation = 'CUBIC'
    with pytest.raises(exporter.media.ConversionError, match='OpenVDB volume interpolation differs'):
        _export(fog, tmp_path / 'stale', cycles=True)

    mat.update_tag()
    assert _one(_export(fog, tmp_path / 'cubic', cycles=True),
                'heterogeneous')['sigma_t']['filter_type'] == 'tricubic'


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_biased_cycles(fog, tmp_path):
    _, scene, _, _ = fog
    if not hasattr(scene.cycles, 'volume_biased'):
        pytest.skip('Blender has no volume integrator switch')
    _grid(fog, 'WORLD')
    scene.cycles.volume_biased = True
    with pytest.raises(Exception, match='biased Cycles volume ray marching'):
        _export(fog, tmp_path, cycles=True)
    # The explicit native volpath selection ignores unused Cycles settings.
    assert _one(_export(fog, tmp_path), 'heterogeneous')
    scene.cycles.volume_biased = False
    assert _one(_export(fog, tmp_path, cycles=True), 'heterogeneous')


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('space', ['OBJECT', 'WORLD'])
def test_openvdb_transform_sample_and_load(fog, tmp_path, space):
    import mitsuba as mi
    _grid(fog, space)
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


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('mode,levels', [('FULL', 0), ('HALF', 65535), ('VARIABLE', 255)])
@pytest.mark.parametrize('cubic', [False, True])
def test_openvdb_precision_and_clipping(fog, tmp_path, mode, levels, cubic):
    import mitsuba as mi
    _, scene, _, _ = fog
    node = _grid(fog, 'WORLD')
    node.inputs['Density Attribute'].default_value = 'thin'
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    obj.material_slots[0].material.cycles.volume_interpolation = 'CUBIC' if cubic else 'LINEAR'
    obj.data.render.precision = mode
    obj.data.render.clipping = .006
    converter = _export(fog, tmp_path)
    medium = _one(converter, 'heterogeneous')
    grid = mi.VolumeGrid(str(tmp_path / medium['sigma_t']['filename']))
    halo = 2 if cubic else 1
    size = 2 + 2 * halo
    assert tuple(grid.size()) == (size, size - 1, size - 1)
    # The two rightmost taps are deactivated before conversion but can
    # still affect values inside the active voxels' interpolation support.
    taps = np.array([.4987, 1., .005, .001])
    if levels:
        taps = np.round(taps * levels) / levels
    raw = np.asarray(grid).reshape(size - 1, size - 1, size)
    values = np.zeros(size)
    values[halo:] = taps[:size - halo]
    np.testing.assert_allclose(raw[halo, halo], values, atol=2e-7)
    x = np.array([-.5, 0., .5, 1., 1.5])
    r = np.abs(x[:, None] - np.arange(-halo, 2 + halo))
    if cubic:
        weights = (np.maximum(2. - r, 0.)**3 - 4. * np.maximum(1. - r, 0.)**3) / 6.
        weights *= (2. / 3.)**2
    else:
        weights = np.maximum(1. - r, 0.)
    expected = 3. * (weights @ values)
    sample = _vdb_interaction(mi, converter, obj, x)
    loaded = converter.dict_to_scene()
    _, _, actual = loaded.shapes()[0].interior_medium().get_scattering_coefficients(sample)
    # The world-to-grid affine transform precedes interpolation in float32.
    # Allow a relative rounding budget at bright sites while retaining the
    # absolute budget at dark sites and the separate raw-grid assertion.
    np.testing.assert_allclose(
        np.asarray(actual), np.tile(expected, (3, 1)),
        atol=2e-6, rtol=8 * np.finfo(np.float32).eps,
    )


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_inactive_source(fog, tmp_path):
    import mitsuba as mi
    _, scene, _, _ = fog
    node = _grid(fog, 'WORLD')
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    obj.data.render.clipping = 1.
    node.inputs['Density Attribute'].default_value = 'thin'
    assert not _export(fog, tmp_path / 'empty').export_ctx.volume_bounds
    # Clipping removes all active voxels in 'thin'. The density field
    # still provides a domain in which the source can be sampled.
    node.inputs['Density Attribute'].default_value = 'density'
    node.inputs['Emission Color'].default_value = (1., 1., 1., 1.)
    attr = node.id_data.nodes.new('ShaderNodeAttribute')
    attr.attribute_name = 'thin'
    node.id_data.links.new(attr.outputs['Fac'], node.inputs['Emission Strength'])
    converter = _export(fog, tmp_path / 'overlap')
    sample = _vdb_interaction(mi, converter, obj, [0., .5])
    target = converter.dict_to_scene()
    m = target.shapes()[0].interior_medium()
    observed = np.asarray(m.eval_emission(sample))
    np.testing.assert_allclose(observed, np.tile([.4987, .74935], (3, 1)), atol=2e-6)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('space,weight', [('WORLD', 1.), ('OBJECT', .25)])
def test_openvdb_emission(fog, tmp_path, space, weight):
    import mitsuba as mi
    node = _grid(fog, space)
    node.inputs['Emission Color'].default_value = (.5, 1., .25, 1.)
    node.inputs['Emission Strength'].default_value = 1.
    with pytest.raises(Exception, match='density grid'):
        _export(fog, tmp_path / 'unbound')
    tree = node.id_data
    density = tree.nodes.new('ShaderNodeVolumeInfo').outputs['Density']
    if weight != 1.:
        mul = tree.nodes.new('ShaderNodeMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[0].default_value = weight
        tree.links.new(density, mul.inputs[1])
        density = mul.outputs[0]
    tree.links.new(density, node.inputs['Emission Strength'])
    if not hasattr(mi.Medium, 'has_emission'):
        with pytest.raises(Exception, match='paired renderer'):
            _export(fog, tmp_path)
        return
    converter = _export(fog, tmp_path)
    medium = _one(converter, 'heterogeneous')
    assert medium['emission_scale'] == pytest.approx(weight * (2. if space == 'WORLD' else 1.))
    assert medium['emission_sampling_rate'] > 0.
    source = medium['emission']
    values = np.array(mi.VolumeGrid(str(tmp_path / source['filename'])))
    profile = np.array((0, .125, 0, 1, 0))[:, None] * [.5, 1., .25]
    np.testing.assert_allclose(values.reshape(3, 3, 5, 3)[1, 1], profile)
    assert len(converter.dict_to_scene().shapes()) == 1
    converter.dict_to_xml(str(tmp_path / 'fog.xml'))
    assert len(mi.load_file(str(tmp_path / 'fog.xml')).shapes()) == 1


@pytest.mark.parametrize('kind', ['Scatter', 'Coefficients'])
@pytest.mark.parametrize('phase,parameters,expected', [
    ('DRAINE', {'Anisotropy': -0.55, 'Alpha': .5}, 'draine'),
    ('DRAINE', {'Anisotropy': .3, 'Alpha': 0.}, 'hg'),
    ('DRAINE', {'Anisotropy': 0., 'Alpha': 1.}, 'rayleigh'),
    ('FOURNIER_FORAND', {'IOR': 1.33, 'Backscatter': .1}, 'fournier_forand'),
    ('MIE', {'Diameter': 20.}, 'blendphase'),
])
def test_scattering_phases(fog, tmp_path, kind, phase, parameters, expected):
    import mitsuba as mi
    _, scene, compat, cube = fog
    scene.cycles.max_bounces = 16
    scene.cycles.volume_bounces = 12
    node = _volume(compat, cube, kind)
    if not hasattr(node, 'phase') or phase not in node.bl_rna.properties['phase'].enum_items:
        pytest.skip(f'{kind} {phase} is unavailable on this Blender version')
    node.phase = phase
    if kind == 'Scatter':
        node.inputs['Color'].default_value = (.6, .6, .6, 1.)
    else:
        node.inputs['Scatter Coefficients'].default_value = (.3,) * 3
        node.inputs['Absorption Coefficients'].default_value = (0.,) * 3
        node.inputs['Emission Coefficients'].default_value = (0.,) * 3
    for k, v in parameters.items():
        node.inputs[k].default_value = v

    converter = _export(fog, tmp_path, cycles=True)
    medium = _one(converter, 'homogeneous')
    field = medium['phase']
    assert field['type'] == expected
    if expected == 'draine':
        assert field['alpha'] == pytest.approx(.5) and field['g'] == pytest.approx(-.55)
    if expected == 'fournier_forand':
        assert field['ior'] == pytest.approx(1.33) and field['backscatter'] == pytest.approx(.1)
    if expected == 'blendphase':
        assert field['phase1']['type'] == 'hg' and field['phase2']['type'] == 'draine'
        assert 0. < field['weight'] < 1.

    assert mi.variant() == 'cuda_ad_rgb'
    loaded = converter.dict_to_scene()
    xml = tmp_path / 'fog.xml'
    converter.dict_to_xml(str(xml))
    restored = mi.load_file(str(xml))
    # A conservative slab under a constant environment should preserve
    # the incoming field. Compare both loader paths at the same seed.
    renders = [np.asarray(mi.render(scene, seed=245, spp=64)) for scene in (loaded, restored)]
    assert all(np.isfinite(x).all() and .92 < x[..., :3].mean() < 1.08 for x in renders)
    assert np.max(np.abs(renders[0][..., :3].mean((0, 1)) -
                         renders[1][..., :3].mean((0, 1)))) < .02


def test_droplet_fit_limits(mi_addon):
    mod = import_module(mi_addon + '.convert.export._phase')
    assert mod.droplet(0.)['phase2']['type'] == 'rayleigh'
    for d in (.004, .1, .1001, .2, .9, 1.499, 1.5, 4.99, 5., 20., 50.):
        field = mod.droplet(d)
        assert 0 <= field['weight'] <= 1
        assert all(abs(field[p].get('g', 0.)) < 1. for p in ('phase1', 'phase2'))
    assert mod.translate('HENYEY_GREENSTEIN', lambda _: -1.)['g'] == -.999
    assert mod.translate('HENYEY_GREENSTEIN', lambda _: .0008)['type'] == 'isotropic'
    assert mod.translate('FOURNIER_FORAND', {'IOR': 1., 'Backscatter': .5}.__getitem__) == {
        'type': 'fournier_forand', 'ior': 1.001, 'backscatter': .499}
    with pytest.raises(mod.ConversionError, match='Backscatter'):
        mod.translate('FOURNIER_FORAND', {'IOR': 1.2, 'Backscatter': 0.}.__getitem__)
    with pytest.raises(mod.ConversionError, match='Alpha'):
        mod.translate('DRAINE', {'Anisotropy': 0., 'Alpha': -.2}.__getitem__)
    with pytest.raises(mod.ConversionError, match='Unsupported'):
        mod.translate('unknown', lambda _: 1.)


def _vdb_interaction(mi, converter, obj, indices):
    """World positions from the OpenVDB fixture's authored transform."""
    import drjit as dr
    local = np.array([[2.25, -2. + i / 4., .75, 1.] for i in indices])
    world = np.asarray(converter.export_ctx.axis_mat) @ np.asarray(obj.matrix_world) @ local.T
    sample = dr.zeros(mi.MediumInteraction3f, len(indices))
    sample.p = mi.Point3f(*world[:3])
    return sample


def _vdb_samples(x, method):
    # All active voxels lie on one line at y=3,z=1. Include both
    # transverse kernels. Cycles uses a cardinal cubic B-spline.
    t = np.abs(x[:, None] - np.arange(-3, 2))
    if method == 'LINEAR':
        return np.maximum(0., 1. - t)
    w = (np.maximum(0., 2. - t) ** 3 - 4 * np.maximum(0., 1. - t) ** 3) / 6.
    return w * (2. / 3.) ** 2


def _vdb_expected_source():
    # The two warmer temperatures have a separate Blender RNA reference.
    # At 1200 K the SVM volume closure retains its negative blue channel.
    light = bpy.data.lights.new('VDB temperatures', 'POINT')
    colors = [[3.965532868, .227897341, -.087813011]]
    try:
        light.use_temperature = True
        for kelvin in (3000., 4800.):
            light.temperature = kelvin
            colors.append(list(light.temperature_color))
    finally:
        bpy.data.lights.remove(light)
    heat = np.asarray([1200., 3000., 4800.])
    bb = np.asarray(colors) * (5.670373e-14 / math.pi * heat ** 4)[:, None]
    emission = np.array([.5, 0., 0., .25, 1.5])[:, None] * [.2, .5, .9] * 2.25
    emission[2:] += bb * [1., .65, .75]
    return emission


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('method', ['LINEAR', 'CUBIC'])
@pytest.mark.parametrize('binding', ['named', 'linked'])
def test_openvdb_independent_fields(fog, tmp_path, method, binding):
    import mitsuba as mi
    assert mi.variant() == 'cuda_ad_rgb'
    _, scene, _, _ = fog
    node = _grid(fog, 'OBJECT')
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    obj.scale = (1.5, -2., .75)
    obj.data.render.precision = 'FULL'
    obj.data.render.clipping = 0.
    mat = obj.material_slots[0].material
    mat.cycles.volume_interpolation = method
    node.inputs['Color'].default_value = (.9, .75, .5, 1.)
    node.inputs['Color Attribute'].default_value = 'color'
    node.inputs['Blackbody Intensity'].default_value = 1.
    node.inputs['Temperature'].default_value = 4800.
    node.inputs['Temperature Attribute'].default_value = 'temperature'
    node.inputs['Blackbody Tint'].default_value = (1., .65, .75, 1.)
    node.inputs['Emission Color'].default_value = (.2, .5, .9, 1.)
    tree = node.id_data
    info = tree.nodes.new('ShaderNodeVolumeInfo')
    field = info.outputs['Flame']
    if binding == 'linked':
        color = tree.nodes.new('ShaderNodeVectorMath')
        color.operation = 'MULTIPLY'
        color.inputs[1].default_value = (.9, .75, .5)
        tree.links.new(info.outputs['Color'], color.inputs[0])
        tree.links.new(color.outputs['Vector'], node.inputs['Color'])
        with pytest.raises(Exception, match='color cannot multiply two fields'):
            _export(fog, tmp_path / 'double')
        node.inputs['Color Attribute'].default_value = ''
        heat = tree.nodes.new('ShaderNodeMath')
        heat.operation = 'MULTIPLY'
        heat.inputs[1].default_value = 4800.
        tree.links.new(info.outputs['Temperature'], heat.inputs[0])
        tree.links.new(heat.outputs[0], node.inputs['Temperature'])
        with pytest.raises(Exception, match='temperature cannot multiply two fields'):
            _export(fog, tmp_path / 'double_heat')
        node.inputs['Temperature Attribute'].default_value = ''
        tree.links.new(info.outputs['Temperature'], node.inputs['Emission Strength'])
        with pytest.raises(Exception, match='dedicated scalar field'):
            _export(fog, tmp_path / 'shared_heat')
    mul = tree.nodes.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = 2.25
    tree.links.new(field, mul.inputs[0])
    tree.links.new(mul.outputs[0], node.inputs['Emission Strength'])
    converter = _export(fog, tmp_path)
    medium = _one(converter, 'heterogeneous')
    halo = 2 if method == 'CUBIC' else 1
    for key in ('sigma_t', 'albedo', 'emission'):
        info = medium[key]
        assert info['filter_type'] == ('tricubic' if halo == 2 else 'trilinear')
        assert not info['accel']
        grid = mi.VolumeGrid(str(tmp_path / info['filename']))
        assert tuple(grid.size()) == (5 + 2 * halo, 1 + 2 * halo, 1 + 2 * halo)
    box = np.asarray(_one(converter, 'cube')['to_world'].matrix)
    tex = np.asarray(medium['sigma_t']['to_world'].matrix)
    size = np.array([5, 1, 1]) + 2 * halo
    for sign in (-1., 1.):
        face = box @ [sign, sign, sign, 1.]
        pos = .5 + sign * (.5 - .5 / size)
        np.testing.assert_allclose(face, tex @ [*pos, 1.], atol=2e-6)
    x = np.array([-4.4, -3., -2., -1.5, -1., -.5, 0., .25, .5, 1., 2.4])
    sample = _vdb_interaction(mi, converter, obj, x)
    coeff = _vdb_samples(x, method)
    scale = math.sqrt(3.) / np.linalg.norm(obj.scale)
    density = coeff @ [0., .25, 0., 2., 0.] * (3. * scale)
    albedo = np.zeros((5, 3))
    albedo[1], albedo[3] = (.25, .5, .75), (1., .6, .2)
    scattering = density[:, None] * (coeff @ albedo) * [.9, .75, .5]
    emission = (coeff @ _vdb_expected_source()) * scale
    # Mixing temperature before evaluating T^4, or multiplying emission
    # by density, both give a different answer in the density-free voxels.
    assert emission[4, 2] < 0. if method == 'LINEAR' else emission[1, 2] > 0.
    loaded = converter.dict_to_scene()
    xml = tmp_path / 'fire.xml'
    converter.dict_to_xml(str(xml))
    for target in (loaded, mi.load_file(str(xml))):
        m = target.shapes()[0].interior_medium()
        sigma_s, sigma_n, sigma_t = m.get_scattering_coefficients(sample)
        observed = np.asarray(m.eval_emission(sample)).T
        assert np.min(np.asarray(sigma_n)) >= -1e-6
        np.testing.assert_allclose(np.asarray(sigma_t), np.tile(density, (3, 1)), atol=2e-5)
        np.testing.assert_allclose(np.asarray(sigma_s).T, scattering, atol=2e-5)
        np.testing.assert_allclose(observed, emission, rtol=8e-4, atol=3e-5)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_clear_flame(fog, tmp_path):
    import mitsuba as mi
    _, scene, _, _ = fog
    node = _grid(fog, 'WORLD')
    node.inputs['Density'].default_value = 0.
    # With extinction off the chosen density grid need not even exist.
    node.inputs['Density Attribute'].default_value = 'unused'
    node.inputs['Emission Color'].default_value = (.4, .4, .4, 1.)
    field = node.id_data.nodes.new('ShaderNodeAttribute')
    field.attribute_name = 'flame'
    node.id_data.links.new(field.outputs['Fac'], node.inputs['Emission Strength'])
    converter = _export(fog, tmp_path)
    params = _one(converter, 'heterogeneous')
    assert params['scale'] == 0. and params['emission_sampling_rate'] > 0.
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    sample = _vdb_interaction(mi, converter, obj, [-3., 0., 1.])
    target = converter.dict_to_scene()
    medium = target.shapes()[0].interior_medium()
    np.testing.assert_allclose(np.asarray(medium.eval_emission(sample)),
                               np.tile([.2, .1, .6], (3, 1)), atol=2e-6)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('case', ['world_source', 'shared', 'separate'])
def test_openvdb_and_world(fog, tmp_path, case):
    import mitsuba as mi
    _, scene, _, _ = fog
    node = _grid(fog, 'OBJECT')
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    obj.material_slots[0].material.cycles.volume_interpolation = 'CUBIC'
    wa = np.array([.25, .125, .25])
    ws = np.array([.125, .25, 0.])
    we = np.array([.375, .125, .25])
    air = _world_coefficients(fog, absorption=wa, scatter=ws, source=we)
    air.inputs['Anisotropy'].default_value = .6
    tree = node.id_data
    info = tree.nodes.new('ShaderNodeVolumeInfo')
    x = np.array([-2.5, -2., -1.5, -1., -.5, 0., .25, .5, 1.])
    coeff = _vdb_samples(x, 'CUBIC')
    density = (coeff @ [0., .25, 0., 2., 0.])[:, None]
    flame = (coeff @ [.5, 0., 0., .25, 1.5])[:, None]
    if case == 'separate':
        tree.nodes.remove(node)
        node = tree.nodes.new('ShaderNodeVolumeCoefficients')
        tree.links.new(node.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
        for name, field in [('Absorption', 'Color'), ('Scatter', 'Density'), ('Emission', 'Flame')]:
            tree.links.new(info.outputs[field], node.inputs[name + ' Coefficients'])
        rgb = np.zeros((5, 3))
        rgb[1], rgb[3] = (.25, .5, .75), (1., .6, .2)
        a, s, e = coeff @ rgb, density, flame
    elif case == 'shared':
        albedo = np.array([.25, .5, .75])
        node.inputs['Color'].default_value = (*albedo, 1.)
        node.inputs['Emission Color'].default_value = (.5, .25, .75, 1.)
        tree.links.new(info.outputs['Flame'], node.inputs['Emission Strength'])
        a, s, e = 3. * density * (1. - albedo), 3. * density * albedo, flame * [.5, .25, .75]
    else:
        a, s, e = 3. * density, 0., 0.
    if case != 'world_source':
        node.inputs['Anisotropy'].default_value = .6
    converter = _export(fog, tmp_path)
    medium = _one(converter, 'heterogeneous')
    assert medium['phase'] == {'type': 'hg', 'g': pytest.approx(.6)}
    assert medium['emission_sampling_rate'] > 0. and medium['majorant_factor'] >= 1.
    boundary = _one(converter, 'cube')
    assert _one(converter, 'orthographic')['medium'] == boundary['exterior']
    sample = _vdb_interaction(mi, converter, obj, x)
    loaded = converter.dict_to_scene()
    xml = tmp_path / 'smoke.xml'
    converter.dict_to_xml(str(xml))
    # OBJECT halves only the local terms because object scale is two.
    for target in (loaded, mi.load_file(str(xml))):
        m = target.shapes()[0].interior_medium()
        sigma_s, sigma_n, sigma_t = m.get_scattering_coefficients(sample)
        assert np.asarray(sigma_n).min() >= -1e-6
        np.testing.assert_allclose(np.asarray(sigma_t).T, wa + ws + (a + s) / 2., atol=3e-6)
        np.testing.assert_allclose(np.asarray(sigma_s).T,
                                   np.broadcast_to(ws + s / 2., (len(x), 3)), atol=3e-6)
        np.testing.assert_allclose(np.broadcast_to(np.asarray(m.eval_emission(sample)).T, (len(x), 3)),
                                   np.broadcast_to(we + e / 2., (len(x), 3)), atol=3e-6)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_signed_world(fog, tmp_path):
    import mitsuba as mi
    _, scene, compat, _ = fog
    _grid(fog, 'WORLD')
    tree = compat.ensure_node_tree(scene.world)
    node = tree.nodes.new('ShaderNodeVolumePrincipled')
    node.inputs['Color'].default_value = (0., 0., 0., 1.)
    node.inputs['Density'].default_value = .125
    node.inputs['Temperature Attribute'].default_value = ''
    node.inputs['Temperature'].default_value = 1200.
    node.inputs['Blackbody Intensity'].default_value = 1.
    tree.links.new(node.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path)
    target = converter.dict_to_scene()
    xml = tmp_path / 'world.xml'
    converter.dict_to_xml(str(xml))
    expected = np.array([3.965532868, .227897341, -.087813011]) * (5.670373e-14 / math.pi * 1200. ** 4)
    for loaded in (target, mi.load_file(str(xml))):
        shape = loaded.shapes()[0]
        for medium in (shape.interior_medium(), shape.exterior_medium()):
            actual = np.asarray(medium.eval_emission(mi.MediumInteraction3f())).ravel()
            np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=2e-6)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_incompatible_world(fog, tmp_path):
    node = _grid(fog, 'WORLD')
    node.inputs['Color'].default_value = (.5, .25, .75, 1.)
    air = _world_coefficients(fog, scatter=(.5,) * 3)
    air.inputs['Anisotropy'].default_value = .6
    with pytest.raises(Exception, match='spatial phase weights'):
        _export(fog, tmp_path / 'weights')
    node.inputs['Anisotropy'].default_value = .6
    node.inputs['Color Attribute'].default_value = 'color'
    with pytest.raises(Exception, match='spatial OpenVDB albedo'):
        _export(fog, tmp_path / 'color')


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('case,reason', [
    ('mismatch', 'voxel lattice'), ('color', 'black Absorption Color'),
    ('empty', 'temperature field'), ('missing', 'missing volume attribute')])
def test_openvdb_unsupported_inputs(fog, tmp_path, case, reason):
    node = _grid(fog, 'WORLD')
    if case == 'color':
        node.inputs['Color Attribute'].default_value = 'color'
        node.inputs['Absorption Color'].default_value = (.5, .25, .75, 1.)
    else:
        node.inputs['Blackbody Intensity'].default_value = 1.
        node.inputs['Temperature Attribute'].default_value = {
            'empty': '', 'mismatch': 'shifted', 'missing': 'absent'}[case]
    with pytest.raises(Exception, match=reason):
        _export(fog, tmp_path)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('kind', ['Scatter', 'Absorption'])
def test_openvdb_density_link(fog, tmp_path, kind):
    node = _grid(fog, 'WORLD')
    tree = node.id_data
    tree.nodes.remove(node)
    closure = tree.nodes.new('ShaderNodeVolume' + kind)
    closure.inputs['Color'].default_value = (.25, .5, .75, 1.)
    field = tree.nodes.new('ShaderNodeVolumeInfo')
    tree.links.new(field.outputs['Density'], closure.inputs['Density'])
    tree.links.new(closure.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path)
    params = _one(converter, 'heterogeneous')
    assert params['scale'] == pytest.approx(1.5)
    assert params['albedo'] == (1. if kind == 'Scatter' else 0.)
    assert len(converter.dict_to_scene().shapes()) == 1


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('source', ['Color', 'Density'])
def test_openvdb_scatter_color(fog, tmp_path, source):
    """A pure scatter closure can use a scalar or RGB scattering field."""
    import mitsuba as mi
    _, scene, _, _ = fog
    original = _grid(fog, 'OBJECT')
    tree = original.id_data
    tree.nodes.remove(original)
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    info = tree.nodes.new('ShaderNodeVolumeInfo')
    scatter = tree.nodes.new('ShaderNodeVolumeScatter')
    scatter.inputs['Density'].default_value = 1.5
    tree.links.new(info.outputs[source], scatter.inputs['Color'])
    tree.links.new(scatter.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path)
    x = np.array([-2., -1.5, -1., -.5, 0.])
    sample = _vdb_interaction(mi, converter, obj, x)
    kernel = _vdb_samples(x, 'LINEAR')
    profile = np.tile([0., .25, 0., 2., 0.], (3, 1)).T
    if source == 'Color':
        profile = np.zeros((5, 3))
        profile[1] = [.25, .5, .75]
        profile[3] = [1., .6, .2]
    expected = .75 * (kernel @ profile)
    medium = converter.dict_to_scene().shapes()[0].interior_medium()
    sigma_s, _, sigma_t = medium.get_scattering_coefficients(sample)
    np.testing.assert_allclose(np.asarray(sigma_s).T, expected, atol=2e-6)
    np.testing.assert_allclose(np.asarray(sigma_t).T, expected, atol=2e-6)
    tree.links.new(info.outputs['Flame'], scatter.inputs['Density'])
    with pytest.raises(Exception, match='scattering cannot multiply'):
        _export(fog, tmp_path / 'product')


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('method', ['LINEAR', 'CUBIC'])
@pytest.mark.parametrize('kind', ['Absorption', 'Scatter'])
def test_openvdb_mixed_closures(fog, tmp_path, method, kind):
    """Mix different density fields, then add an independently bound emitter."""
    import mitsuba as mi
    _, scene, _, _ = fog
    original = _grid(fog, 'OBJECT')
    tree = original.id_data
    tree.nodes.remove(original)
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    obj.material_slots[0].material.cycles.volume_interpolation = method
    info = tree.nodes.new('ShaderNodeVolumeInfo')
    left = tree.nodes.new('ShaderNodeVolumeAbsorption')
    right = tree.nodes.new('ShaderNodeVolume' + kind)
    left.inputs['Color'].default_value = (.25, .5, .75, 1.)
    right.inputs['Color'].default_value = (.75, .25, .5, 1.)
    tree.links.new(info.outputs['Density'], left.inputs['Density'])
    tree.links.new(info.outputs['Flame'], right.inputs['Density'])
    mixture = tree.nodes.new('ShaderNodeMixShader')
    mixture.inputs[0].default_value = .4
    tree.links.new(left.outputs[0], mixture.inputs[1])
    tree.links.new(right.outputs[0], mixture.inputs[2])
    source = tree.nodes.new('ShaderNodeEmission')
    source.inputs['Color'].default_value = (.2, .5, .8, 1.)
    tree.links.new(info.outputs['Temperature'], source.inputs['Strength'])
    combined = tree.nodes.new('ShaderNodeAddShader')
    tree.links.new(mixture.outputs[0], combined.inputs[0])
    tree.links.new(source.outputs[0], combined.inputs[1])
    tree.links.new(combined.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path)
    x = np.array([-3., -2.5, -2., -1.5, -1., -.5, 0., .25, .5, 1.])
    sample = _vdb_interaction(mi, converter, obj, x)
    kernel = _vdb_samples(x, method)
    absorb = (.6 * (kernel @ [0., .25, 0., 2., 0.]))[:, None] * [.75, .5, .25]
    second = (.4 * (kernel @ [.5, 0., 0., .25, 1.5]))[:, None]
    scatter = np.zeros_like(absorb)
    if kind == 'Scatter':
        scatter = second * [.75, .25, .5]
    else:
        absorb += second * [.25, .75, .5]
    source = (kernel @ [0., 0., .25, .625, 1.])[:, None] * [.2, .5, .8]
    loaded = converter.dict_to_scene()
    xml = tmp_path / 'mixture.xml'
    converter.dict_to_xml(str(xml))
    for target in (loaded, mi.load_file(str(xml))):
        m = target.shapes()[0].interior_medium()
        sigma_s, sigma_n, sigma_t = m.get_scattering_coefficients(sample)
        assert np.min(np.asarray(sigma_n)) >= -1e-6
        np.testing.assert_allclose(np.asarray(sigma_t).T, .5 * (absorb + scatter), atol=3e-6)
        np.testing.assert_allclose(np.asarray(sigma_s).T, .5 * scatter, atol=3e-6)
        np.testing.assert_allclose(np.asarray(m.eval_emission(sample)).T, .5 * source, atol=3e-6)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
@pytest.mark.parametrize('density', ['Density', 'Color'])
@pytest.mark.parametrize('method', ['LINEAR', 'CUBIC'])
def test_openvdb_coefficient_links(fog, tmp_path, density, method):
    """Both transport coefficients can share a field with an independent source."""
    import mitsuba as mi
    _, scene, _, _ = fog
    node = _grid(fog, 'WORLD')
    tree = node.id_data
    tree.nodes.remove(node)
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    obj.data.render.precision = 'FULL'
    obj.data.render.clipping = 0.
    obj.material_slots[0].material.cycles.volume_interpolation = method
    closure = tree.nodes.new('ShaderNodeVolumeCoefficients')
    info = tree.nodes.new('ShaderNodeVolumeInfo')
    vec = tree.nodes.new('ShaderNodeVectorMath')
    vec.operation = 'SCALE'
    vec.inputs['Scale'].default_value = 2.
    source = 'Color' if density == 'Density' else 'Density'
    tree.links.new(info.outputs[density], vec.inputs[0])
    tree.links.new(vec.outputs['Vector'], closure.inputs['Absorption Coefficients'])
    tree.links.new(info.outputs[density], closure.inputs['Scatter Coefficients'])
    tree.links.new(info.outputs[source], closure.inputs['Emission Coefficients'])
    tree.links.new(closure.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    converter = _export(fog, tmp_path / 'linked')
    params = _one(converter, 'heterogeneous')
    assert params['albedo'] == pytest.approx(1. / 3.)
    target = converter.dict_to_scene()
    medium = target.shapes()[0].interior_medium()
    x = np.array([-2.5, -2., -1.5, -1., -.5, 0., .25, .5, 1.])
    sample = _vdb_interaction(mi, converter, obj, x)
    coeff = _vdb_samples(x, method)
    rgb = np.zeros((5, 3))
    rgb[1], rgb[3] = (.25, .5, .75), (1., .6, .2)
    profiles = {'Density': np.tile(coeff @ [0., .25, 0., 2., 0.], (3, 1)),
                'Color': (coeff @ rgb).T}
    sigma_s, _, sigma_t = medium.get_scattering_coefficients(sample)
    np.testing.assert_allclose(np.asarray(sigma_t), 3. * profiles[density], atol=2e-5)
    np.testing.assert_allclose(np.asarray(sigma_s), profiles[density], atol=2e-5)
    np.testing.assert_allclose(np.asarray(medium.eval_emission(sample)), profiles[source], atol=2e-5)
    # Distinct supports need independent coefficient lookups at each point.
    tree.links.new(info.outputs['Flame'], closure.inputs['Scatter Coefficients'])
    folder = tmp_path / 'separate'
    converter = _export(fog, folder)
    params = _one(converter, 'heterogeneous')
    assert {'sigma_a', 'sigma_s', 'emission'} <= params.keys()
    assert not {'sigma_t', 'albedo'} & params.keys()
    loaded = converter.dict_to_scene()
    converter.dict_to_xml(str(folder / 'independent.xml'))
    scatter = np.tile(coeff @ [.5, 0., 0., .25, 1.5], (3, 1))
    for target in (loaded, mi.load_file(str(folder / 'independent.xml'))):
        medium = target.shapes()[0].interior_medium()
        sigma_s, sigma_n, sigma_t = medium.get_scattering_coefficients(sample)
        np.testing.assert_allclose(np.asarray(sigma_s), scatter, atol=2e-5)
        np.testing.assert_allclose(np.asarray(sigma_t), 2. * profiles[density] + scatter, atol=2e-5)
        assert np.min(np.asarray(sigma_n)) >= -1e-6
        np.testing.assert_allclose(np.asarray(medium.eval_emission(sample)), profiles[source], atol=2e-5)


@pytest.mark.skipif('MI_VDB_FIXTURE' not in os.environ, reason='requires tools/openvdb fixture')
def test_openvdb_color_emission_link(fog, tmp_path):
    import mitsuba as mi
    _, scene, _, _ = fog
    node = _grid(fog, 'WORLD')
    obj, = (o for o in scene.objects if o.type == 'VOLUME')
    tree = node.id_data
    info = tree.nodes.new('ShaderNodeVolumeInfo')
    tree.links.new(info.outputs['Density'], node.inputs['Density'])
    node.inputs['Emission Strength'].default_value = .75
    tree.links.new(info.outputs['Color'], node.inputs['Emission Color'])
    # The default attribute and the explicit input would square the density.
    with pytest.raises(Exception, match='cannot multiply two fields'):
        _export(fog, tmp_path / 'squared')
    node.inputs['Density Attribute'].default_value = ''
    converter = _export(fog, tmp_path / 'direct')
    target = converter.dict_to_scene()
    medium = target.shapes()[0].interior_medium()
    sample = _vdb_interaction(mi, converter, obj, [-2., 0.])
    expected = .75 * np.array([[.25, .5, .75], [1., .6, .2]])
    np.testing.assert_allclose(np.asarray(medium.eval_emission(sample)).T, expected, atol=2e-5)
    tree.links.new(info.outputs['Flame'], node.inputs['Emission Strength'])
    with pytest.raises(Exception, match='two spatial inputs'):
        _export(fog, tmp_path / 'product')


def test_emission_blackbody_signed(fog, tmp_path):
    import mitsuba as mi
    _, _, compat, cube = fog
    node = _volume(compat, cube, 'Principled', density=0.)
    node.inputs['Blackbody Intensity'].default_value = 1.
    node.inputs['Temperature Attribute'].default_value = ''
    node.inputs['Temperature'].default_value = 1200.
    converter = _export(fog, tmp_path)
    target = converter.dict_to_scene()
    xml = tmp_path / 'signed.xml'
    converter.dict_to_xml(str(xml))
    expected = np.array([3.965532868, .227897341, -.087813011]) * (5.670373e-14 / math.pi * 1200. ** 4)
    for scene in (target, mi.load_file(str(xml))):
        m = scene.shapes()[0].interior_medium()
        observed = np.asarray(m.eval_emission(mi.MediumInteraction3f())).ravel()
        np.testing.assert_allclose(observed, expected, rtol=4e-5, atol=2e-6)
