"""Round-trip measured diffuse spectra and calibrated incident light."""

import math

import bpy
import numpy as np
import pytest


WAVELENGTHS = (400., 500., 610., 750.)
REFLECTANCES = ((.1, .3, .8, .2), (.8, .5, .2, .3))
LIGHT = (.25, .4, .9, .35)


def _surface(scene, name, x, units):
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    if tree is None:
        from bl_ext.user_default.mitsuba_blender.compat import ensure_node_tree
        tree = ensure_node_tree(material)
    tree.nodes.clear()
    shader = tree.nodes.new('ShaderNodeBsdfDiffuse')
    shader.inputs['Color'].default_value = (.15, .4, .3, 1.)
    shader.inputs['Roughness'].default_value = 0.
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(shader.outputs[0], output.inputs['Surface'])
    bpy.ops.mesh.primitive_plane_add(size=.7 * units, location=(x * units, 0., 0.))
    obj = bpy.context.object
    obj.data.materials.append(material)
    return obj, material, shader


def _settings(samples):
    return {'wavelengths_nm': list(WAVELENGTHS), 'values': list(samples)}


@pytest.fixture
def scene_case(hsr_cuda_scene):
    _, scene = hsr_cuda_scene
    bpy.data.objects['Light'].hide_render = True
    bpy.data.objects['Cube'].hide_render = True
    scene.world = None
    return hsr_cuda_scene


def _convert(case, xml, reflectances, **options):
    exporter, _ = case
    kwargs = dict(render=True, fail_on_scene_loss=True, reconstruct_rgb_spectra=True,
                  measured_reflectances=reflectances)
    converter = exporter.SceneConverter(**{**kwargs, **options})
    converter.set_path(str(xml))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), ignore_background=False)
    return converter


def _diffuse_spectra(data):
    return [node['bsdf']['reflectance'] for node in data.values()
            if isinstance(node, dict) and node.get('type') == 'twosided'
            and node['bsdf'].get('type') == 'diffuse']


@pytest.mark.parametrize('kind,units', [('SUN', 100.), ('POINT', 1.), ('POINT', 100.)])
def test_measured_diffuse_transport(scene_case, tmp_path, kind, units):
    import mitsuba as mi

    _, scene = scene_case
    materials = [_surface(scene, name, x, units)[1]
                 for name, x in [('Measured A', -1.), ('Measured B', 1.)]]
    data = bpy.data.lights.new('Calibrated illuminant', kind)
    if kind == 'POINT':
        data.shadow_soft_size = 0.
    else:
        data.angle = 0.
    light = bpy.data.objects.new('Calibrated illuminant', data)
    light.location.z = 2. * units
    light.visible_camera = False
    scene.collection.objects.link(light)

    xml = tmp_path / 'measured.xml'
    spectra = {mat: _settings(samples) for mat, samples in zip(materials, REFLECTANCES)}
    quantity = 'radiant_intensity' if kind == 'POINT' else 'irradiance'
    stage = _convert(scene_case, xml, spectra, scene_units_per_meter=units,
                     measured_sources={light: {**_settings(LIGHT), 'quantity': quantity}})
    previews = _diffuse_spectra(stage.export_ctx.scene_data)
    assert len(previews) == 2 and previews[0] == previews[1]
    assert previews == _diffuse_spectra(
        _convert(scene_case, tmp_path / 'rgb.xml', None, reconstruct_rgb_spectra=False).scene_dict())
    assert [field['type'] for field in _diffuse_spectra(stage.scene_dict())] == ['irregular'] * 2
    stage.dict_to_xml(str(xml))

    mi.set_variant('cuda_ad_spectral')
    try:
        for target in (mi.load_file(str(xml)), stage.dict_to_scene()):
            for x, rho in zip((-1., 1.), REFLECTANCES):
                ray = mi.Ray3f(mi.Point3f(x * units, 0., .5 * units), mi.Vector3f(0., 0., -1.))
                ray.wavelengths = mi.Spectrum(*WAVELENGTHS)
                sampler = mi.load_dict({'type': 'independent'})
                sampler.seed(42, 1)
                L, valid = target.integrator().sample(target, sampler, ray)[:2]
                assert bool(valid[0])
                irradiance = np.array(LIGHT)
                if kind == 'POINT':
                    irradiance *= 2. / math.sqrt(5.) ** 3
                expected = np.array(rho) * irradiance / math.pi
                actual = np.array(L).reshape(-1)
                print(kind, units, x, 'Lo', actual.tolist(), 'max error', abs(actual - expected).max())
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7)
    finally:
        mi.set_variant('cuda_ad_rgb')


def test_measured_black_and_output_snapshot(scene_case, tmp_path):
    import mitsuba as mi

    _, scene = scene_case
    _, material, _ = _surface(scene, 'Measured black', 0., 1.)
    black = _settings((0., 0., 0., 0.))
    xml = tmp_path / 'black.xml'
    stage = _convert(scene_case, xml, {material: black})
    assert _diffuse_spectra(stage.scene_dict()) == [{'type': 'uniform', 'value': 0.}]
    with pytest.raises(ValueError, match='cuda_ad_spectral'):
        stage.dict_to_scene()
    stage.dict_to_xml(str(xml))
    mi.set_variant('cuda_ad_spectral')
    try:
        assert len(mi.load_file(str(xml)).shapes()) == 1
        assert len(stage.dict_to_scene().shapes()) == 1
    finally:
        mi.set_variant('cuda_ad_rgb')
    black['values'][0] = .1
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        stage.scene_dict()


@pytest.mark.parametrize('case,error', [
    ('collapsed_grid', 'strictly increasing'), ('nonfinite', 'within'),
    ('negative', 'within'), ('above_one', 'within'),
    ('unbound', 'not exported'), ('hidden', 'not exported'),
    ('name', 'original Materials'), ('rough', 'zero-roughness'),
    ('texture', 'zero-roughness'), ('materialx', 'cannot replace a MaterialX graph'),
    ('override', 'without a material override'), ('rgb', 'opt-in spectral export'),
])
def test_reject_unsupported_measured_reflectances(scene_case, tmp_path, case, error):
    _, scene = scene_case
    obj, material, shader = _surface(scene, 'Measured', 0., 1.)
    settings = _settings(REFLECTANCES[0])
    kwargs = {}
    if case == 'collapsed_grid':
        settings['wavelengths_nm'] = [400., 400.000001, 610., 750.]
    elif case in {'nonfinite', 'negative', 'above_one'}:
        settings['values'][0] = {'nonfinite': math.nan, 'negative': -.001, 'above_one': 1.01}[case]
    elif case == 'unbound':
        material = material.copy()
    elif case == 'hidden':
        obj.hide_render = True
    elif case == 'name':
        material = material.name
    elif case == 'rough':
        shader.inputs['Roughness'].default_value = .01
    elif case == 'texture':
        tree = material.node_tree
        texture = tree.nodes.new('ShaderNodeTexNoise')
        tree.links.new(texture.outputs['Color'], shader.inputs['Color'])
    elif case == 'materialx':
        material.mitsuba.materialx_file = str(tmp_path / 'fixture.mtlx')
    elif case == 'override':
        bpy.context.view_layer.material_override = material
    elif case == 'rgb':
        kwargs['reconstruct_rgb_spectra'] = False
    from bl_ext.user_default.mitsuba_blender.convert import ConversionError

    with pytest.raises(ConversionError, match=error):
        _convert(scene_case, tmp_path / 'input.xml', {material: settings}, **kwargs)


def test_all_placements_share_one_measured_material(scene_case, tmp_path):
    _, scene = scene_case
    _, material, _ = _surface(scene, 'Repeated', -1., 1.)
    twin, _, _ = _surface(scene, 'Twin preview', 1., 1.)
    twin.data.materials[0] = material
    stage = _convert(scene_case, tmp_path / 'repeated.xml', {material: _settings(REFLECTANCES[0])})
    assert len(_diffuse_spectra(stage.scene_dict())) == 1
    assert _diffuse_spectra(stage.scene_dict())[0]['type'] == 'irregular'


def _texture_mix(scene, path, interpolation):
    import mitsuba as mi

    obj, material, first = _surface(scene, 'Measured coverage', 0., 1.)
    tree = material.node_tree
    output = tree.get_output_node('CYCLES')
    second = tree.nodes.new('ShaderNodeBsdfDiffuse')
    second.inputs['Roughness'].default_value = 0.
    second.inputs['Color'].default_value = first.inputs['Color'].default_value
    mix = tree.nodes.new('ShaderNodeMixShader')
    tree.links.new(first.outputs[0], mix.inputs[1])
    tree.links.new(second.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs['Surface'])

    # Deliberately unrelated RGB and asymmetric alpha. PNG row zero is
    # the top row and the Blender UV origin is at the bottom left.
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[:, :, :3] = [200, 25, 150]
    pixels[:, :, 3] = [[0, 64], [192, 255]]
    mi.Bitmap(pixels).write(str(path))
    image = bpy.data.images.load(str(path))
    image.alpha_mode = 'STRAIGHT'
    texture = tree.nodes.new('ShaderNodeTexImage')
    texture.image = image
    texture.interpolation = interpolation
    texture.extension = 'EXTEND'
    tree.links.new(texture.outputs['Alpha'], mix.inputs['Fac'])
    return obj, material, first, mix, texture


def _mix_profile():
    a = _settings(REFLECTANCES[0])
    b = _settings(REFLECTANCES[1])
    b['wavelengths_nm'] = [405., 515., 635., 760.]
    return {'mix': [a, b]}


def _find_blend(data):
    blend, = (node for node in data.values()
              if isinstance(node, dict) and node.get('type') == 'blendbsdf')
    return blend


@pytest.mark.parametrize('interpolation,packed', [('Closest', False), ('Linear', False), ('Linear', True)])
def test_measured_texture_xml_and_dict(scene_case, tmp_path, interpolation, packed):
    import mitsuba as mi

    _, scene = scene_case
    _, material, _, _, texture = _texture_mix(scene, tmp_path / 'mask.png', interpolation)
    if packed:
        texture.image.alpha_mode = 'CHANNEL_PACKED'
        texture.image.pack()
        (tmp_path / 'mask.png').unlink()
    data = bpy.data.lights.new('Calibrated illuminant', 'SUN')
    data.angle = 0.
    light = bpy.data.objects.new('Calibrated illuminant', data)
    light.visible_camera = False
    scene.collection.objects.link(light)

    xml = tmp_path / 'spectral' / 'masked.xml'
    profile = _mix_profile()
    stage = _convert(scene_case, xml, {material: profile}, scene_units_per_meter=1.,
                     measured_sources={light: {**_settings(LIGHT), 'quantity': 'irradiance'}})
    preview = _find_blend(stage.export_ctx.scene_data)
    assert preview['bsdf1'] == preview['bsdf2']
    original = _convert(scene_case, tmp_path / 'rgb' / 'masked.xml', None,
                        reconstruct_rgb_spectra=False)
    assert preview == _find_blend(original.scene_dict())
    calibrated = _find_blend(stage.scene_dict())
    assert calibrated['weight'] == preview['weight']
    assert [calibrated[a]['bsdf']['reflectance']['type'] for a in ('bsdf1', 'bsdf2')] == ['irregular'] * 2
    stage.dict_to_xml(str(xml))
    knots = [430., 500., 645., 750.]
    rho_a, rho_b = [np.interp(knots, arm['wavelengths_nm'], arm['values'])
                    for arm in profile['mix']]
    irradiance = np.interp(knots, WAVELENGTHS, LIGHT)
    positions = [(-.175, .175, 0.), (.175, .175, 64.),
                 (-.175, -.175, 192.), (.175, -.175, 255.)]
    if interpolation == 'Linear':
        positions.append((0., 0., (0. + 64. + 192. + 255.) / 4.))
    mi.set_variant('cuda_ad_spectral')
    try:
        runs = []
        for source, target in [('XML', mi.load_file(str(xml))), ('dict', stage.dict_to_scene())]:
            measured = []
            for x, y, alpha8 in positions:
                ray = mi.Ray3f(mi.Point3f(x, y, .5), mi.Vector3f(0., 0., -1.))
                ray.wavelengths = mi.Spectrum(*knots)
                sampler = mi.load_dict({'type': 'independent'})
                sampler.seed(42, 1)
                value, valid = target.integrator().sample(target, sampler, ray)[:2]
                assert bool(valid[0])
                actual = np.array(value).reshape(-1)
                alpha = alpha8 / 255.
                reflectance = (1. - alpha) * rho_a + alpha * rho_b
                expected = reflectance * irradiance / math.pi
                path_kind = 'packed' if packed else 'external'
                print(interpolation, path_kind, source, x, y, 'alpha', alpha, 'Lo', actual.tolist(),
                      'max error', abs(actual - expected).max())
                np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=5e-7)
                measured.append(actual)
                si = target.ray_intersect(ray)
                for choose in (0., .99):
                    bs, throughput = si.bsdf().sample(mi.BSDFContext(), si, choose, [.27, .61])
                    np.testing.assert_allclose(np.array(throughput).reshape(-1), reflectance,
                                               rtol=3e-5, atol=5e-7)
                    np.testing.assert_allclose(float(bs.pdf[0]), float(bs.wo.z[0]) / math.pi,
                                               rtol=3e-5, atol=5e-7)
            runs.append(measured)
        np.testing.assert_array_equal(*runs)
    finally:
        mi.set_variant('cuda_ad_rgb')
    profile['mix'][1]['values'][0] = .1
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        stage.scene_dict()


@pytest.mark.parametrize('case,error', [
    ('missing_uv', 'render UVs'), ('missing_image', 'Image Texture Alpha'),
    ('lost_file', 'Image Texture Alpha'),
    ('color_socket', 'Image Texture Alpha'), ('projection', 'Image Texture Alpha'),
    ('alpha_ignored', 'Image Texture Alpha'), ('no_alpha', 'Image Texture Alpha'),
    ('nonlambert', 'two constant'),
    ('bad_arity', 'two tables'), ('bad_spectrum', 'within'),
])
def test_refuse_unsupported_measured_texture(scene_case, tmp_path, case, error):
    from bl_ext.user_default.mitsuba_blender.convert import ConversionError

    _, scene = scene_case
    obj, material, shader, mix, texture = _texture_mix(scene, tmp_path / 'mask.png', 'Linear')
    profile = _mix_profile()
    if case == 'missing_uv':
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    elif case == 'missing_image':
        texture.image = None
    elif case == 'lost_file':
        assert texture.image.channels == 4
        (tmp_path / 'mask.png').unlink()
    elif case == 'color_socket':
        material.node_tree.links.new(texture.outputs['Color'], mix.inputs['Fac'])
    elif case == 'projection':
        texture.projection = 'BOX'
    elif case == 'alpha_ignored':
        texture.image.alpha_mode = 'NONE'
    elif case == 'no_alpha':
        import mitsuba as mi
        path = tmp_path / 'opaque.png'
        mi.Bitmap(np.zeros((2, 2, 3), dtype=np.uint8)).write(str(path))
        texture.image = bpy.data.images.load(str(path))
    elif case == 'nonlambert':
        shader.inputs['Roughness'].default_value = .1
    elif case == 'bad_arity':
        profile['mix'].pop()
    elif case == 'bad_spectrum':
        profile['mix'][1]['values'][0] = 1.1
    with pytest.raises(ConversionError, match=error):
        _convert(scene_case, tmp_path / 'masked.xml', {material: profile})
