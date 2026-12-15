"""Blender-authored measured sources round-trip as physical spectral profiles."""

import math

import bpy
import numpy as np
import pytest


_WAVELENGTHS = [400., 500., 610., 750.]
_VALUES = [.25, .4, .9, .35]
_ROLES = {'POINT': 'radiant_intensity', 'SPOT': 'radiant_intensity',
          'SUN': 'irradiance', 'AREA': 'radiance', 'WORLD': 'radiance'}


def _table(kind):
    return {'wavelengths_nm': _WAVELENGTHS.copy(), 'values': _VALUES.copy(),
            'quantity': _ROLES[kind]}


def _object(scene, kind='POINT', name='Calibrated', units=100., data=None):
    light = data or bpy.data.lights.new(name, kind)
    if kind in {'POINT', 'SPOT'}:
        light.shadow_soft_size = 0.
    if kind == 'SUN':
        light.angle = math.radians(24.)
    if kind == 'AREA':
        light.shape = 'RECTANGLE'
        light.size = units
        light.size_y = .6 * units
    obj = bpy.data.objects.new(name, light)
    obj.location.z = 2. * units
    obj.visible_camera = False
    scene.collection.objects.link(obj)
    return obj


@pytest.fixture
def measured_scene(hsr_cuda_scene):
    exporter, scene = hsr_cuda_scene
    bpy.data.objects['Light'].hide_render = True
    scene.world = None
    return exporter, scene


def _convert(case, path, sources, units=100., **kwargs):
    exporter, _ = case
    settings = dict(render=True, fail_on_scene_loss=True, reconstruct_rgb_spectra=True,
                    measured_sources=sources, scene_units_per_meter=units)
    converter = exporter.SceneConverter(**{**settings, **kwargs})
    converter.set_path(str(path))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), ignore_background=False)
    return converter


@pytest.mark.parametrize('kind,units', [('POINT', 1.), ('POINT', 100.), ('SPOT', 100.),
                                         ('AREA', 100.), ('WORLD', 100.), ('SUN', 100.)])
def test_measured_source_xml_irradiance(measured_scene, tmp_path, kind, units):
    import drjit as dr
    import mitsuba as mi

    _, scene = measured_scene
    if kind == 'WORLD':
        owner = bpy.data.worlds.new('Measured sky')
        scene.world = owner
    else:
        owner = _object(scene, kind, units=units)
    xml = tmp_path / 'measured.xml'
    converter = _convert(measured_scene, xml, {owner: _table(kind)}, units)
    with pytest.raises(ValueError, match='cuda_ad_spectral'):
        converter.dict_to_scene()
    converter.dict_to_xml(str(xml))

    mi.set_variant('cuda_ad_spectral')
    try:
        for target in (mi.load_file(str(xml)), converter.dict_to_scene()):
            light, = target.emitters()
            it = dr.zeros(mi.Interaction3f)
            it.p = mi.Point3f(0.)
            it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
            n = 64
            idx = dr.arange(mi.UInt32, n * n)
            u = mi.Point2f(mi.Float(idx % n) + .5, mi.Float(idx // n) + .5) / n
            ds, weight = light.sample_direction(it, u)
            assert dr.all(dr.isfinite(weight), axis=None)
            irradiance = np.array(dr.mean(weight * dr.maximum(ds.d.z, 0.), axis=1)).reshape(-1)
            expected = np.array(_VALUES)
            if kind in {'POINT', 'SPOT'}:
                expected = expected / 4.
            elif kind == 'WORLD':
                expected = expected * math.pi
            elif kind == 'AREA':
                # Integrate cos(receiver) cos(source) / distance² over the
                # physical rectangular area, independently of scene scale.
                x, w = np.polynomial.legendre.leggauss(32)
                weights = w[:, None] * w[None, :]
                denominator = 4. + (.5 * x[:, None]) ** 2 + (.3 * x[None, :]) ** 2
                expected = expected * np.sum(weights * 4. / denominator ** 2) * .5 * .3
            np.testing.assert_allclose(irradiance, expected, rtol=.006, atol=2e-6)
            if kind == 'SPOT':
                it.p = mi.Point3f(8. * units, 0., 0.)
                _, out_of_cone = light.sample_direction(it, [.5, .5])
                assert dr.all(out_of_cone == 0., axis=None)
    finally:
        mi.set_variant('cuda_ad_rgb')


def _points(data):
    points = []
    for emitter in data.values():
        if isinstance(emitter, dict) and emitter.get('type') == 'point':
            points.append((tuple(emitter['position']), emitter['intensity']))
    return sorted(points)


def test_exact_object_overrides_and_rgb_preview(measured_scene, tmp_path):
    _, scene = measured_scene
    light = _object(scene, name='Measured')
    twin = _object(scene, name='Same datablock', data=light.data)
    twin.location.x = 5.
    baseline = _convert(measured_scene, tmp_path / 'rgb.xml', None, reconstruct_rgb_spectra=False)
    staged = _convert(measured_scene, tmp_path / 'spectral.xml', {light: _table('POINT')})
    assert _points(staged.export_ctx.scene_data) == _points(baseline.scene_dict())
    measured, unmeasured = _points(staged.scene_dict())
    assert measured[0][0] == 0. and measured[1]['type'] == 'irregular'
    assert unmeasured[0][0] == 5. and unmeasured[1]['type'] == 'rgb'


@pytest.mark.parametrize('case,error', [
    ('hidden', 'not exported'), ('unlinked', 'not exported'), ('clone', 'not exported'),
    ('linked', 'local light data'), ('instance', 'non-instanced'),
    ('evaluated', 'original datablocks'), ('finite_point', 'stock point'),
    ('non_lambert_area', 'stock area'), ('anisotropic_spot', 'uniform object scale'),
    ('negative_scale', 'nonsingular placement'), ('units', 'scene_units_per_meter'),
    ('collapsed_grid', 'strictly increasing'), ('nonfinite', 'nonnegative'),
    ('underflow', 'sampling range'), ('negative', 'nonnegative'),
    ('wrong_units', 'requires radiant_intensity'), ('zero_preview', 'nonzero RGB preview'),
])
def test_reject_unsupported_measured_source(measured_scene, tmp_path, case, error):
    _, scene = measured_scene
    kind = {'non_lambert_area': 'AREA', 'anisotropic_spot': 'SPOT'}.get(case, 'POINT')
    obj = _object(scene, kind)
    table = _table(kind)
    units = 100.
    if case == 'hidden':
        obj.hide_render = True
    elif case == 'unlinked':
        scene.collection.objects.unlink(obj)
    elif case == 'clone':
        obj = obj.copy()
    elif case == 'linked':
        filename = tmp_path / 'source-library.blend'
        bpy.data.libraries.write(str(filename), {obj})
        scene.collection.objects.unlink(obj)
        with bpy.data.libraries.load(str(filename), link=True) as (_, target):
            target.objects = [obj.name]
        obj = target.objects[0]
        scene.collection.objects.link(obj)
    elif case == 'instance':
        scene.collection.objects.unlink(obj)
        collection = bpy.data.collections.new('Measured collection')
        collection.objects.link(obj)
        instance = bpy.data.objects.new('Measured instance', None)
        instance.instance_type = 'COLLECTION'
        instance.instance_collection = collection
        scene.collection.objects.link(instance)
    elif case == 'evaluated':
        bpy.context.view_layer.update()
        obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    elif case == 'finite_point':
        obj.data.shadow_soft_size = .25
    elif case == 'non_lambert_area':
        obj.data.spread = .5
    elif case == 'anisotropic_spot':
        obj.scale.x = 2.
    elif case == 'negative_scale':
        obj.scale.x = -1.
    elif case == 'units':
        units = 0.
    elif case == 'collapsed_grid':
        table['wavelengths_nm'] = (450., 450.000001, 550., 650.)
    elif case == 'nonfinite':
        table['values'][1] = float('nan')
    elif case == 'negative':
        table['values'][1] = -1.
    elif case == 'underflow':
        table['values'] = (1e-90,) * 4
    elif case == 'wrong_units':
        table['quantity'] = 'radiance'
    elif case == 'zero_preview':
        obj.data.energy = 0.
    with pytest.raises(Exception, match=error):
        _convert(measured_scene, tmp_path / 'rejected.xml', {obj: table}, units)


def test_multiply_matched_source(measured_scene, mi_addon):
    from importlib import import_module

    _, scene = measured_scene
    obj = _object(scene)
    module = import_module(mi_addon + '.convert.export.measured_sources')
    sources = module.MeasuredSources({obj: _table('POINT')}, 100., True)
    params = {'type': 'point'}
    sources.bind(obj, params)
    with pytest.raises(Exception, match='more than one exported placement'):
        sources.bind(obj, {'type': 'point'})
    with pytest.raises(Exception, match='lost its exact exported placement'):
        sources.apply({'emit-collision': params.copy()})

    world = bpy.data.worlds.new('Mapped environment')
    sources = module.MeasuredSources({world: _table('WORLD')}, 100., True)
    with pytest.raises(Exception, match='requires a stock constant emitter'):
        sources.bind(world, {'type': 'envmap'})


@pytest.mark.parametrize('changed', ['flag', 'scale', 'values', 'mapping', 'added'])
def test_measured_sources_reject_late_changes(measured_scene, tmp_path, changed):
    _, scene = measured_scene
    obj = _object(scene)
    data = None if changed == 'added' else {obj: _table('POINT')}
    converter = _convert(measured_scene, tmp_path / 'old.xml', data)
    if changed == 'flag':
        converter.reconstruct_rgb_spectra = False
    elif changed == 'scale':
        converter.scene_units_per_meter = 10.
    elif changed == 'values':
        data[obj]['values'][0] *= 2.
    else:
        converter.measured_sources = {obj: _table('POINT')} if changed == 'added' else None
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.dict_to_xml(str(tmp_path / 'too_late.xml'))


def test_measured_sources_and_measured_media_share_scene_scale(measured_scene, tmp_path, mi_addon):
    from importlib import import_module

    _, scene = measured_scene
    compat = import_module(mi_addon + '.compat')
    material = bpy.data.materials.new('Measured Volume with Light')
    tree = compat.ensure_node_tree(material)
    tree.nodes.clear()
    volume = tree.nodes.new('ShaderNodeVolumeCoefficients')
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(volume.outputs[0], output.inputs['Volume'])
    cube = bpy.data.objects['Cube']
    cube.data.materials.clear()
    cube.data.materials.append(material)
    scene.render.engine = 'MITSUBA'
    scene.mitsuba.use_cycles_path = False
    scene.mitsuba.active_integrator = 'volpathmis'
    light = _object(scene, units=100.)
    medium = {'wavelengths_nm': _WAVELENGTHS, 'sigma_s': [0., 1., 0., 1.],
              'sigma_t': [0., 40., 80., 50.], 'g': .25}
    converter = _convert(measured_scene, tmp_path / 'both.xml',
                         {light: _table('POINT')}, measured_media={material: medium})
    data = converter.scene_dict()
    native_medium, = [v for v in data.values() if isinstance(v, dict) and v.get('type') == 'homogeneous']
    assert native_medium['scale'] == pytest.approx(.8)
    _, spectrum = _points(data)[0]
    np.testing.assert_allclose(list(map(float, spectrum['values'].split())), np.array(_VALUES) * 1e4)
    medium['g'] = .5
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()
