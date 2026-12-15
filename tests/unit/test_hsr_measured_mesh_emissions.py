"""Constant spectral mesh radiance on repeated emissive material slots."""

from importlib import import_module

import bpy
import numpy as np
import pytest


_WAVELENGTHS = [400., 503., 611., 760.]
_VALUES = [.25, .125, .75, .5]


def _mesh(scene, addon):
    bpy.data.objects['Cube'].hide_render = bpy.data.objects['Light'].hide_render = True
    scene.world = None
    material = bpy.data.materials.new('Measured mesh')
    tree = import_module(addon + '.compat').ensure_node_tree(material)
    tree.nodes.clear()
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Color'].default_value = (.8, .6, .4, 1.)
    emission.inputs['Strength'].default_value = .2
    tree.links.new(emission.outputs[0], output.inputs['Surface'])

    mesh = bpy.data.meshes.new('Repeated slots')
    mesh.from_pydata([(2 * i + x, y, 0) for i in range(3)
                      for x, y in ((0, 0), (1, 0), (0, 1))], [],
                     [(0, 1, 2), (3, 4, 5), (6, 7, 8)])
    # One populated empty slot and one unpopulated emissive slot.
    for slot in (material, None, material, material):
        mesh.materials.append(slot)
    for i, face in enumerate(mesh.polygons):
        face.material_index = i
    for y in (0., 5.):
        obj = bpy.data.objects.new('Placement', mesh)
        obj.scale = (2., 3., 1.)
        obj.location.y = y
        scene.collection.objects.link(obj)
    return material, emission, mesh


def _convert(exporter, material, xml, *, paired=None, **settings):
    table = {'quantity': 'radiance', 'reference_strength': .1,
             'wavelengths_nm': _WAVELENGTHS.copy(), 'values': _VALUES.copy(), **settings}
    converter = exporter.SceneConverter(
        render=True, fail_on_scene_loss=True, reconstruct_rgb_spectra=True,
        use_cycles_surface=paired, scene_units_per_meter=100.,
        measured_mesh_emissions={material: table} if material is not None else None)
    converter.set_path(str(xml))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter


def test_measured_mesh_radiance(hsr_cuda_scene, tmp_path, mi_addon):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, _, _ = _mesh(scene, mi_addon)
    xml = tmp_path / 'mesh.xml'
    converter = _convert(exporter, material, xml)
    bindings = converter.export_ctx.measured_mesh_emissions
    assert bindings.placement_counts() == {material.name: 4}
    with pytest.raises(ValueError, match='cuda_ad_spectral'):
        converter.dict_to_scene()
    converter.dict_to_xml(str(xml))
    mi.set_variant('cuda_ad_spectral')
    try:
        for target in (mi.load_file(str(xml)), converter.dict_to_scene()):
            assert len(target.emitters()) == 4
            for light in target.emitters():
                for side in (-1., 1.):
                    it = dr.zeros(mi.Interaction3f)
                    it.p = mi.Point3f(0., 0., side * 2.)
                    it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
                    ds, weight = light.sample_direction(it, [.32, .47])
                    assert dr.all(ds.pdf > 0.)
                    # A unit right triangle scaled by 2 and 3 has area 3.
                    expected = ds.dist ** 2 / (3. * dr.abs(dr.dot(ds.d, ds.n)))
                    dr.assert_allclose(ds.pdf, expected, rtol=2.e-5)
                    dr.assert_allclose(light.pdf_direction(it, ds), expected, rtol=2.e-5)
                    for radiance in (weight * ds.pdf, light.eval_direction(it, ds)):
                        np.testing.assert_allclose(np.asarray(radiance).reshape(-1),
                                                   2. * np.array(_VALUES), rtol=2.e-5)
    finally:
        mi.set_variant('cuda_ad_rgb')
    converter.measured_mesh_emissions[material]['reference_strength'] = .2
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()


@pytest.mark.parametrize('case,error', [('empty', 'Missing materials'), ('override', 'override'),
                                         ('linked', 'direct constant'), ('duplicate', 'one packed'),
                                         ('one_sided', 'two-sided')])
def test_measured_mesh_placement_guards(hsr_cuda_scene, tmp_path, mi_addon, case, error):
    exporter, scene = hsr_cuda_scene
    material, emission, mesh = _mesh(scene, mi_addon)
    if case == 'empty':
        for face in mesh.polygons:
            face.material_index = 1
        mesh.update()
    elif case == 'override':
        bpy.context.view_layer.material_override = material
    elif case == 'linked':
        tree = material.node_tree
        value = tree.nodes.new('ShaderNodeValue')
        value.outputs[0].default_value = 2.
        tree.links.new(value.outputs[0], emission.inputs['Strength'])
    with pytest.raises(import_module(mi_addon + '.convert').ConversionError, match=error):
        converter = _convert(exporter, material, tmp_path / 'mesh.xml')
        data = converter.export_ctx.scene_data
        shape = next(x for x in data.values() if isinstance(x, dict) and 'emitter' in x)
        if case == 'duplicate':
            data['reused'] = shape.copy()
        elif case == 'one_sided':
            shape['emitter']['twosided'] = False
        converter.scene_dict()


def _blackbody(material, emission, temperature):
    tree = material.node_tree
    source = tree.nodes.new('ShaderNodeBlackbody')
    source.inputs['Temperature'].default_value = temperature
    tree.links.new(source.outputs['Color'], emission.inputs['Color'])
    return source


@pytest.mark.parametrize('temperature', [3500., 6000., 4123.456])
def test_measured_mesh_blackbody_reference(hsr_cuda_scene, tmp_path, mi_addon, temperature):
    exporter, scene = hsr_cuda_scene
    material, emission, _ = _mesh(scene, mi_addon)
    source = _blackbody(material, emission, temperature)
    xml = tmp_path / 'led.xml'
    converter = _convert(exporter, material, xml, reference_temperature_K=temperature)
    shapes = [v for v in converter.scene_dict().values() if isinstance(v, dict) and 'emitter' in v]
    assert len(shapes) == 4
    for shape in shapes:
        profile = shape['emitter']['radiance']
        assert profile['type'] == 'irregular'
        np.testing.assert_array_equal(np.fromstring(profile['values'], sep=' '), 2. * np.array(_VALUES))
    converter.dict_to_xml(str(xml))
    source.inputs['Temperature'].default_value = float(np.nextafter(np.float32(temperature), np.float32(1.e4)))
    with pytest.raises(import_module(mi_addon + '.convert').ConversionError, match='reference_temperature_K'):
        converter.scene_dict()


@pytest.mark.parametrize('case', ['missing', 'unlinked', 'linked', 'muted', 'animated',
                                  'driver', 'reroute', 'wrong', 'texture', 'late_link', 'late_strength'])
def test_measured_mesh_blackbody_guards(hsr_cuda_scene, tmp_path, mi_addon, case):
    exporter, scene = hsr_cuda_scene
    material, emission, _ = _mesh(scene, mi_addon)
    tree = material.node_tree
    source = _blackbody(material, emission, 3500.)
    socket = source.inputs['Temperature']
    settings = {'reference_temperature_K': 3500.}
    if case == 'missing':
        settings.clear()
    elif case == 'unlinked':
        tree.nodes.remove(source)
    elif case == 'linked':
        value = tree.nodes.new('ShaderNodeValue')
        value.outputs[0].default_value = 3500.
        tree.links.new(value.outputs[0], socket)
    elif case == 'muted':
        source.mute = True
    elif case == 'animated':
        socket.keyframe_insert('default_value', frame=1)
    elif case == 'driver':
        socket.driver_add('default_value').driver.expression = '3500'
    elif case == 'reroute':
        reroute = tree.nodes.new('NodeReroute')
        tree.links.new(source.outputs[0], reroute.inputs[0])
        tree.links.new(reroute.outputs[0], emission.inputs['Color'])
    elif case == 'texture':
        texture = tree.nodes.new('ShaderNodeTexImage')
        tree.links.new(texture.outputs['Color'], emission.inputs['Color'])
    elif case == 'wrong':
        settings['reference_temperature_K'] = 6000.
    if case.startswith('late_'):
        converter = _convert(exporter, material, tmp_path / 'led.xml', **settings)
        if case == 'late_link':
            _blackbody(material, emission, 3500.)
        else:
            emission.inputs['Strength'].default_value *= 2.
        with pytest.raises(ValueError, match='Repeat scene_to_dict'):
            converter.scene_dict()
    else:
        with pytest.raises(import_module(mi_addon + '.convert').ConversionError):
            _convert(exporter, material, tmp_path / 'led.xml', **settings)


def _principled_mesh(scene, addon):
    material, emission, _ = _mesh(scene, addon)
    tree = material.node_tree
    target = tree.get_output_node('CYCLES')
    shader = tree.nodes.new('ShaderNodeBsdfPrincipled')
    shader.inputs['Base Color'].default_value = (.4, .2, .7, 1.)
    shader.inputs['Roughness'].default_value = .23
    shader.inputs['Emission Color'].default_value = emission.inputs['Color'].default_value
    shader.inputs['Emission Strength'].default_value = emission.inputs['Strength'].default_value
    tree.links.new(shader.outputs[0], target.inputs['Surface'])
    tree.nodes.remove(emission)
    return material, shader


def test_measured_principled_preserves_bsdf(hsr_cuda_scene, tmp_path, mi_addon):
    exporter, scene = hsr_cuda_scene
    material, shader = _principled_mesh(scene, mi_addon)
    base = _convert(exporter, None, tmp_path / 'base.xml', paired=True).scene_dict()
    xml = tmp_path / 'led.xml'
    converter = _convert(exporter, material, xml, paired=True)
    data = converter.scene_dict()
    assert converter.export_ctx.measured_mesh_emissions.placement_counts() == {material.name: 4}
    for key, shape in data.items():
        if not isinstance(shape, dict) or 'emitter' not in shape:
            continue
        original = base[key]
        bsdf = original['bsdf']['id']
        assert shape['bsdf'] == original['bsdf']
        assert data[bsdf] == base[bsdf] and data[bsdf]['type'] == 'blender_principled'
        assert original['emitter'] == converter.export_ctx.scene_data[key]['emitter']
        assert shape['emitter']['twosided'] is True
        profile = shape['emitter']['radiance']
        assert profile['type'] == 'irregular'
        np.testing.assert_array_equal(np.fromstring(profile['wavelengths'], sep=' '), _WAVELENGTHS)
        np.testing.assert_array_equal(np.fromstring(profile['values'], sep=' '), 2. * np.array(_VALUES))
    converter.dict_to_xml(str(xml))
    shader.inputs['Emission Strength'].default_value *= 2.
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()


@pytest.mark.parametrize('case', ['Emission Color', 'Emission Strength', 'Base Color', 'linked_alpha',
                                  'Alpha', 'Sheen Weight', 'Coat Weight', 'Transmission Weight',
                                  'animated', 'temperature', 'collapsed_knots'])
def test_measured_principled_guards(hsr_cuda_scene, tmp_path, mi_addon, case):
    exporter, scene = hsr_cuda_scene
    material, shader = _principled_mesh(scene, mi_addon)
    settings = {}
    if case in {'Emission Color', 'Emission Strength', 'Base Color', 'linked_alpha'}:
        texture = material.node_tree.nodes.new('ShaderNodeTexImage')
        target = 'Alpha' if case == 'linked_alpha' else case
        material.node_tree.links.new(texture.outputs['Color'], shader.inputs[target])
    elif case == 'temperature':
        settings['reference_temperature_K'] = 3500.
    elif case == 'collapsed_knots':
        settings['wavelengths_nm'] = [400., 400. + 1.e-8, 500., 700.]
    elif case == 'animated':
        shader.inputs['Emission Strength'].keyframe_insert('default_value', frame=1)
    else:
        shader.inputs[case].default_value = .5
    error = 'increasing' if case == 'collapsed_knots' else 'static'
    with pytest.raises(import_module(mi_addon + '.convert').ConversionError, match=error):
        _convert(exporter, material, tmp_path / 'led.xml', paired=True, **settings)


@pytest.mark.parametrize('case', ['animated', 'bool', 'string', 'renamed', 'layer',
                                  'transform', 'material', 'preview', 'sheet'])
def test_mesh_radiance_identity(hsr_cuda_scene, tmp_path, mi_addon, case):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    invalid = import_module(mi_addon + '.convert').ConversionError
    xml = tmp_path / 'led.xml'
    if case == 'sheet':
        material, shader = _principled_mesh(scene, mi_addon)
        shader.inputs['Thin Wall'].default_value = True
        shader.inputs['Subsurface Weight'].default_value = .5
        with pytest.raises(invalid, match='static opaque'):
            _convert(exporter, material, xml, paired=True)
        return
    material, shader, _ = _mesh(scene, mi_addon)
    if case == 'animated':
        shader.inputs['Color'].keyframe_insert('default_value', frame=1)
        with pytest.raises(invalid, match='static mesh emission'):
            _convert(exporter, material, xml)
    elif case in ('bool', 'string'):
        entry = True if case == 'bool' else '1'
        with pytest.raises(invalid, match='real numbers'):
            _convert(exporter, material, xml, values=[entry, .1, .2, .3])
    else:
        converter = _convert(exporter, material, xml)
        data = converter.export_ctx.scene_data
        shape = next(x for x in data.values() if isinstance(x, dict) and 'emitter' in x)
        if case == 'renamed':
            material.name = 'Other light'
        elif case == 'layer':
            bpy.context.view_layer.material_override = material
        elif case == 'transform':
            shape['to_world'] = mi.ScalarTransform4f().scale([2., 2., 2.])
        elif case == 'material':
            shape['bsdf']['id'] = 'default-bsdf'
        else:
            shape['emitter']['radiance']['value'][0] = 0.
        with pytest.raises(ValueError if case == 'renamed' else invalid):
            converter.scene_dict()


@pytest.mark.parametrize('case', ['out_of_range', 'collinear', 'rounded'])
def test_mesh_radiance_geometry(hsr_cuda_scene, tmp_path, mi_addon, case):
    exporter, scene = hsr_cuda_scene
    material, _, mesh = _mesh(scene, mi_addon)
    error = 'nondegenerate'
    if case == 'out_of_range':
        mesh.polygons[1].material_index = 19
        error = 'cannot clamp'
    elif case == 'collinear':
        mesh.vertices[2].co = (2., 0., 0.)
    else:
        for obj in scene.objects:
            if obj.data == mesh:
                obj.location.x = 1.e28
    mesh.update()
    with pytest.raises(import_module(mi_addon + '.convert').ConversionError, match=error):
        _convert(exporter, material, tmp_path / 'led.xml')
