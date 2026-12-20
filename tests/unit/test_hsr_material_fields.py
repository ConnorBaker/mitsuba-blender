"""CUDA shader and scene checks for graphs used by the Blender splash files."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _f12, _nodes
from test_hsr_surfaces import _surface


def _hit(loaded, x=.25, y=.4):
    import mitsuba as mi
    si = loaded.ray_intersect(mi.Ray3f(mi.Point3f(x, y, 3), mi.Vector3f(0, 0, -1)))
    assert si.is_valid()[0]
    return si


@pytest.mark.parametrize('kind, dims, name', [
    ('ShaderNodeTexNoise', '1D', 'noise_texture'),
    ('ShaderNodeTexNoise', '2D', 'noise_texture'),
    ('ShaderNodeTexNoise', '3D', 'noise_texture'),
    ('ShaderNodeTexNoise', '4D', 'noise_texture'),
    ('ShaderNodeTexWhiteNoise', '2D', 'white_noise'),
])
def test_noise_mapping(hsr_cuda_scene, tmp_path, kind, dims, name):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    noise = tree.nodes.new(kind)
    noise.noise_dimensions = dims
    if dims == '2D':
        coord = tree.nodes.new('ShaderNodeTexCoord')
        mapping = tree.nodes.new('ShaderNodeMapping')
        mapping.inputs['Location'].default_value = (-.27, 0, 0)
        mapping.inputs['Scale'].default_value = (2., 3., 1.)
        tree.links.new(coord.outputs['UV'], mapping.inputs['Vector'])
        tree.links.new(mapping.outputs['Vector'], noise.inputs['Vector'])
    tree.links.new(noise.outputs['Color'], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')['base_color']
    assert (params['type'], params['dimensions'], params['channel']) == (name, int(dims[0]), 'color')
    if dims == '2D':
        assert params['vector']['vector']['type'] == 'blender_uv'
    elif dims != '1D':
        assert params['vector']['channel'] == 'Generated'
    loaded = converter.dict_to_scene()
    field = mi.load_dict(params)
    pixel = np.array(field.eval_3(_hit(loaded), True))
    assert np.isfinite(pixel).all() and pixel.max() > pixel.min()


@pytest.mark.parametrize('source, expected', [
    ('Generated', (.625, .7, 1.)), ('Object', (.25, .4, 1.)), ('Position', (2.25, .4, 1.)),
])
def test_procedural_coordinate(hsr_cuda_scene, tmp_path, source, expected):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    bpy.data.objects['Cube'].location.x = 2.
    tree = mat.node_tree
    coord = tree.nodes.new('ShaderNodeNewGeometry' if source == 'Position' else 'ShaderNodeTexCoord')
    tree.links.new(coord.outputs[source], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    field = mi.load_dict(converter.export_ctx.data_get('mat-Surface')['base_color'])
    loaded = converter.dict_to_scene()
    values = np.array(field.eval_3(_hit(loaded, 2.25), True)).reshape(-1)
    np.testing.assert_allclose(values, expected, atol=2e-5)


def test_generated_gradient_emitter(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene, 'ShaderNodeEmission')
    bpy.data.objects['Cube'].location.x = 2.
    tree = mat.node_tree
    grad = tree.nodes.new('ShaderNodeTexGradient')
    tree.links.new(grad.outputs['Color'], shader.inputs['Color'])
    converter = _export(exporter, tmp_path)
    shape, = _nodes(converter, 'packed')
    params = shape['emitter']['radiance']
    assert params['vector']['type'] == 'math'
    # An area light's direction sample can carry position but no shape pointer.
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(2.25, .4, 1.)
    assert dr.allclose(mi.load_dict(params).eval_3(si, True), .625)
    assert converter.dict_to_scene() is not None


@pytest.mark.parametrize('index', [1, 2])
def test_emission_translucent_mix(hsr_cuda_scene, tmp_path, index):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, mix = _surface(scene, 'ShaderNodeMixShader')
    tree = mat.node_tree
    emit = tree.nodes.new('ShaderNodeEmission')
    emit.inputs['Strength'].default_value = 10.
    translucent = tree.nodes.new('ShaderNodeBsdfTranslucent')
    facing = tree.nodes.new('ShaderNodeLayerWeight')
    tree.links.new(facing.outputs['Facing'], mix.inputs['Fac'])
    tree.links.new(emit.outputs['Emission'], mix.inputs[index])
    tree.links.new(translucent.outputs['BSDF'], mix.inputs[3-index])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'blendbsdf'
    assert params[f'bsdf{3-index}']['type'] == 'translucent'
    assert params['weight']['type'] == 'layer_weight'
    loaded = converter.dict_to_scene()
    # The emitter reads the selected triangle's interpolated corner normal.
    # An empty interaction has no shape or primitive to evaluate.
    si = _hit(loaded)
    si.wi = mi.Vector3f(0., .8, .6)
    emitted = si.emitter(loaded).eval(si)
    dr.assert_allclose(emitted, 6. if index == 1 else 4., atol=1.e-6)
    image = np.array(mi.render(loaded, spp=2))
    assert np.isfinite(image).all() and image.max() > 0


def test_blackbody_constant(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene, 'ShaderNodeEmission')
    tree = mat.node_tree
    blackbody = tree.nodes.new('ShaderNodeBlackbody')
    blackbody.inputs['Temperature'].default_value = 2200
    tree.links.new(blackbody.outputs['Color'], shader.inputs['Color'])
    shape, = _nodes(_export(exporter, tmp_path), 'packed')
    red, green, blue = shape['emitter']['radiance']['value']
    assert red > 1 and red > green > blue >= 0.


@pytest.mark.parametrize("radius,via_value,world,expected", [
    (0., False, 3.5, 3.5), (0., True, 3.5, 3.5), (0., False, None, 10.),
    (0., False, 0., 0.), (1.25, False, 3.5, 1.25),
    (0., "Position", 3.5, None),
])
def test_ambient_occlusion_distance(hsr_cuda_scene, tmp_path, radius, via_value, world, expected):
    exporter, scene = hsr_cuda_scene
    scene.world = None if world is None else bpy.data.worlds.new("Occlusion")
    if scene.world is not None:
        scene.world.light_settings.distance = world
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new("ShaderNodeAmbientOcclusion")
    if via_value == "Position":
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        separate = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(geometry.outputs["Position"], separate.inputs["Vector"])
        tree.links.new(separate.outputs["Z"], node.inputs["Distance"])
    elif via_value:
        value = tree.nodes.new("ShaderNodeValue")
        value.outputs[0].default_value = radius
        tree.links.new(value.outputs[0], node.inputs["Distance"])
    else:
        node.inputs["Distance"].default_value = radius
    tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get("mat-Surface")["base_color"]
    assert params["type"] == "ambient_occlusion"
    if expected is not None:
        assert params["distance"] == expected
    else:
        # A runtime field evaluating to zero still means no AO sampling.
        import drjit as dr
        import mitsuba as mi
        ao = mi.load_dict(params)
        si = dr.zeros(mi.SurfaceInteraction3f, 2)
        si.p = mi.Point3f(0, 0, mi.Float([0., 1.25]))
        dr.assert_allclose(ao.distance.eval_1(si), [0., 1.25])


def test_ambient_occlusion_binding(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    from mitsuba.python.plugins.textures import ambient_occlusion as ao

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeAmbientOcclusion')
    node.samples = 2
    tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    assert converter.export_ctx.uses_ambient_occlusion
    with converter.bound_scene() as loaded:
        assert ao.bound_count() > 0
        image = np.array(mi.render(loaded, spp=1))
        assert np.isfinite(image).all() and image.max() > 0
    assert ao.bound_count() == 0
    assert np.isfinite(_f12(scene, tmp_path / 'ao.exr')).all()
    assert ao.bound_count() == 0


def test_normal_vector_sum(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    addition = tree.nodes.new('ShaderNodeVectorMath')
    addition.operation = 'ADD'
    normal = tree.nodes.new('ShaderNodeNormalMap')
    normal.convention = 'DIRECTX'
    normal.inputs['Color'].default_value = (.5, .875, 1., 1.)
    bump = tree.nodes.new('ShaderNodeBump')
    tree.links.new(normal.outputs['Normal'], addition.inputs[0])
    tree.links.new(bump.outputs['Normal'], addition.inputs[1])
    tree.links.new(addition.outputs[0], shader.inputs['Normal'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    encoded = mi.load_dict(params['normalmap']).eval_3(dr.zeros(mi.SurfaceInteraction3f), True)
    actual = np.array(encoded).reshape(-1) * 2 - 1
    expected = np.array([0, -.6, 1.8])
    np.testing.assert_allclose(actual, expected / np.linalg.norm(expected), atol=1e-6)


def test_transparent_light_path(hsr_cuda_scene, tmp_path, monkeypatch):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, mix = _surface(scene, 'ShaderNodeMixShader')
    tree = mat.node_tree
    indicator = tree.nodes.new('ShaderNodeMath')
    indicator.operation = 'ADD'
    path = tree.nodes.new('ShaderNodeLightPath')
    for i, event in enumerate(('Is Shadow Ray', 'Is Diffuse Ray')):
        tree.links.new(path.outputs[event], indicator.inputs[i])
    glass = tree.nodes.new('ShaderNodeBsdfGlass')
    glass.distribution = 'GGX'
    glass.inputs['Roughness'].default_value = 0.
    clear = tree.nodes.new('ShaderNodeBsdfTransparent')
    tree.links.new(indicator.outputs[0], mix.inputs[0])
    tree.links.new(glass.outputs[0], mix.inputs[1])
    tree.links.new(clear.outputs[0], mix.inputs[2])
    if not hasattr(mi.SurfaceInteraction3f, 'ray_mask'):
        with pytest.raises(exporter.export_context.ExportLoss) as loss:
            _export(exporter, tmp_path / 'guard')
        assert loss.value.key == 'transparent_visibility/Surface'
        monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', loss.value.key)
        converter = _export(exporter, tmp_path / 'proxy')
        shape, = _nodes(converter, 'packed')
        assert not shape['visible_diffuse'] and not shape['visible_shadow']
        assert converter.export_ctx.accepted_losses == {loss.value.key: 1}
    else:
        import drjit as dr
        converter = _export(exporter, tmp_path)
        assert not converter.export_ctx.accepted_losses
        params = converter.export_ctx.data_get('mat-Surface')
        assert params['type'] == 'mask'
        si = dr.zeros(mi.SurfaceInteraction3f, 4)
        si.ray_mask = mi.UInt32([int(getattr(mi.RayMask, e))
                                for e in ('Camera', 'Glossy', 'Shadow', 'Diffuse')])
        opacity = mi.load_dict(params['opacity']).eval_1(si, True)
        dr.assert_allclose(opacity, mi.Float([1, 1, 0, 0]))
    assert converter.dict_to_scene() is not None


def test_light_path_depth_requires_state(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    path = tree.nodes.new('ShaderNodeLightPath')
    tree.links.new(path.outputs['Ray Depth'], shader.inputs['Roughness'])
    with pytest.raises(exporter.export_context.ExportLoss) as loss:
        _export(exporter, tmp_path)
    assert loss.value.key == 'light_path'


def test_light_path_radiance_is_guarded(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene, 'ShaderNodeEmission')
    tree = mat.node_tree
    path = tree.nodes.new('ShaderNodeLightPath')
    tree.links.new(path.outputs['Is Camera Ray'], shader.inputs['Strength'])
    with pytest.raises(exporter.export_context.ExportLoss) as loss:
        _export(exporter, tmp_path)
    key = ('material_fallback/Surface' if hasattr(mi.SurfaceInteraction3f, 'ray_mask')
           else 'light_path')
    assert loss.value.key == key


def test_procedural_bump(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi
    from mitsuba.python.plugins.textures import bump

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    coords = tree.nodes.new('ShaderNodeTexCoord')
    gradient = tree.nodes.new('ShaderNodeTexGradient')
    perturb = tree.nodes.new('ShaderNodeBump')
    perturb.inputs['Distance'].default_value = .6
    tree.links.new(coords.outputs['Generated'], gradient.inputs['Vector'])
    tree.links.new(gradient.outputs['Fac'], perturb.inputs['Height'])
    tree.links.new(perturb.outputs['Normal'], shader.inputs['Normal'])
    converter = _export(exporter, tmp_path)
    field = converter.export_ctx.data_get('mat-Surface')['normalmap']
    assert field['type'] == ('bump' if getattr(bump.Bump, 'supports_position_offsets', False)
                             else 'blender_bumpmap')
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    encoded = mi.load_dict(field).eval_3(si, True)
    normal = si.to_world(mi.Vector3f(2 * encoded - 1))
    dr.assert_allclose(normal, dr.normalize(mi.Vector3f(-.3, 0., 1.)), atol=.003)
