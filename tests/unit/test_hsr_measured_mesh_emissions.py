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


def _primary_image(scene, addon, folder):
    import mitsuba as mi

    material, shader = _principled_mesh(scene, addon)
    tree = material.node_tree
    mesh = bpy.data.meshes['Repeated slots']
    uv = mesh.uv_layers.new(name='Render')
    for corner in uv.uv:
        corner.vector = (.5, .5)
    path = folder / 'rgba.png'
    rgba = np.array([[[255, 128, 64, 128], [0, 255, 0, 0]]], np.uint8)
    mi.Bitmap(rgba).write(str(path))
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(path))
    tex.image.alpha_mode = 'STRAIGHT'
    tex.extension = 'CLIP'
    tex.interpolation = 'Linear'
    tree.links.new(tex.outputs['Color'], shader.inputs['Emission Color'])
    tree.links.new(tex.outputs['Alpha'], shader.inputs['Alpha'])
    table = {'quantity': 'radiance', 'reference_strength': .1, 'wavelengths_nm': _WAVELENGTHS,
             'primaries': {'r': [2., 0., 0., .1], 'g': [0., 3., 0., .4], 'b': [0., 0., 4., .9]}}
    return material, shader, mesh, tex, table


def _primary_export(exporter, material, table, xml):
    converter = exporter.SceneConverter(
        render=True, fail_on_scene_loss=True, reconstruct_rgb_spectra=True,
        use_cycles_surface=True, scene_units_per_meter=1.,
        measured_mesh_emissions={material: table})
    converter.set_path(str(xml))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter


def test_primary_image_requires_linear_rec709(hsr_cuda_scene, tmp_path, mi_addon, monkeypatch):
    class OtherBasis(tuple):
        def from_rec709_linear_to_scene_linear(self):
            return self[1], self[0], self[2]

    exporter, scene = hsr_cuda_scene
    material, _, _, _, table = _primary_image(scene, mi_addon, tmp_path)
    measured = import_module(mi_addon + '.convert.export.measured_mesh_emissions')
    monkeypatch.setattr(measured, 'Color', OtherBasis)
    with pytest.raises(measured.ConversionError, match='linear Rec.709'):
        _primary_export(exporter, material, table, tmp_path / 'mesh.xml')


def test_measured_primary_image(hsr_cuda_scene, tmp_path, mi_addon):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, _, _, tex, table = _primary_image(scene, mi_addon, tmp_path)
    xml = tmp_path / 'mesh.xml'
    converter = _primary_export(exporter, material, table, xml)
    assert converter.export_ctx.measured_mesh_emissions.placement_counts() == {material.name: 4}
    converter.dict_to_xml(str(xml))
    # Bilinear filtering of the associated bytes followed by unassociation
    # gives encoded [1, .5, .25]. The transparent green contributes zero.
    color = ((np.array([1., .5, .25]) + .055) / 1.055) ** 2.4
    drive = color * 2. * (64. / 255.)
    expected = drive @ np.array(list(table['primaries'].values()))
    mi.set_variant('cuda_ad_spectral')
    try:
        for loaded in (mi.load_file(str(xml)), converter.dict_to_scene()):
            assert len(loaded.emitters()) == 4
            for e in loaded.emitters():
                for side in (1., -1.):
                    it = dr.zeros(mi.Interaction3f)
                    it.p = mi.Point3f(0., 0., side * 2.)
                    it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
                    ds, weight = e.sample_direction(it, [.32, .47])
                    dr.assert_allclose(ds.uv, [.5, .5])
                    assert dr.all(ds.pdf > 0.)
                    for observed in (weight * ds.pdf, e.eval_direction(it, ds)):
                        np.testing.assert_allclose(np.array(observed).reshape(-1), expected, rtol=3e-5)
    finally:
        mi.set_variant('cuda_ad_rgb')
    table['primaries']['r'][1] = .1
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()
    table['primaries']['r'][1] = 0.
    tex.extension = 'REPEAT'
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()


@pytest.mark.parametrize('case', [
    'no_uv', 'other_alpha', 'no_alpha', 'wrong_space', 'channel_packed',
    'mapped', 'sheen', 'incomplete', 'mixed', 'temperature', 'negative',
    'nonfinite', 'black', 'bad_length', 'overflow', 'underflow', 'changed_graph',
])
def test_measured_primary_guards(hsr_cuda_scene, tmp_path, mi_addon, case):
    exporter, scene = hsr_cuda_scene
    error = import_module(mi_addon + '.convert').ConversionError
    material, shader, mesh, tex, table = _primary_image(scene, mi_addon, tmp_path)
    tree = material.node_tree
    if case == 'no_uv':
        mesh.uv_layers.remove(mesh.uv_layers[0])
    elif case == 'other_alpha':
        other = tree.nodes.new('ShaderNodeTexImage')
        other.image = tex.image
        tree.links.new(other.outputs['Alpha'], shader.inputs['Alpha'])
    elif case == 'no_alpha':
        tree.links.remove(shader.inputs['Alpha'].links[0])
    elif case == 'wrong_space':
        tex.image.colorspace_settings.is_data = True
    elif case == 'channel_packed':
        tex.image.alpha_mode = 'CHANNEL_PACKED'
    elif case == 'mapped':
        vector = tree.nodes.new('ShaderNodeTexCoord')
        tree.links.new(vector.outputs['UV'], tex.inputs['Vector'])
    elif case == 'sheen':
        shader.inputs['Sheen Weight'].default_value = .5
    elif case == 'incomplete':
        del table['primaries']['g']
    elif case == 'mixed':
        table['values'] = _VALUES
    elif case == 'temperature':
        table['reference_temperature_K'] = 3000.
    elif case == 'negative':
        table['primaries']['g'][0] = -.5
    elif case == 'nonfinite':
        table['primaries']['b'][2] = float('nan')
    elif case == 'black':
        table['primaries']['r'] = [0.] * 4
    elif case == 'bad_length':
        table['primaries']['r'].pop()
    elif case == 'overflow':
        table['primaries']['r'][1] = 3.e38
    elif case == 'underflow':
        table['reference_strength'] = 1.
        table['primaries']['r'][0] = 1.2e-38
    else:
        c = _primary_export(exporter, material, table, tmp_path / 'mesh.xml')
        slot = next(v for v in c.export_ctx.scene_data.values()
                    if isinstance(v, dict) and 'emitter' in v)
        slot['emitter']['radiance']['in0']['in0']['filename'] = 'wrong.png'
        with pytest.raises(error, match='preview changed'):
            c.scene_dict()
        return
    with pytest.raises(error):
        _primary_export(exporter, material, table, tmp_path / 'mesh.xml')


def _mix_mesh(scene, addon, arm):
    owner, emission, mesh = _mesh(scene, addon)
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.normals_split_custom_set_from_vertices([(.6, 0., .8)] * len(mesh.vertices))
    tree = owner.node_tree
    mix = tree.nodes.new('ShaderNodeMixShader')
    mask = tree.nodes.new('ShaderNodeLayerWeight')
    mask.inputs['Blend'].default_value = .75
    other = tree.nodes.new('ShaderNodeBsdfTranslucent')
    tree.links.new(mask.outputs['Facing'], mix.inputs[0])
    tree.links.new(emission.outputs[0], mix.inputs[arm])
    tree.links.new(other.outputs[0], mix.inputs[3 - arm])
    tree.links.new(mix.outputs[0], tree.get_output_node('CYCLES').inputs['Surface'])
    return owner, emission, mask, mix


@pytest.mark.parametrize('arm', [1, 2])
def test_measured_facing_mask(hsr_cuda_scene, tmp_path, mi_addon, arm):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    owner, _, mask, _ = _mix_mesh(scene, mi_addon, arm)
    xml = tmp_path / 'lamp.xml'
    converter = _convert(exporter, owner, xml, paired=True, mix_input=arm)
    converter.dict_to_xml(str(xml))
    mi.set_variant('cuda_ad_spectral')
    try:
        exported = mi.load_file(str(xml))
        assert len(exported.emitters()) == 4
        for e in exported.emitters():
            it = dr.zeros(mi.Interaction3f)
            it.p = mi.Point3f(3., 2.5, [-3., 3.])
            it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
            ds, weight = e.sample_direction(it, [.32, .47])
            # Object scale is (2, 3, 1). A geometric frame would have
            # normal (0, 0, 1), losing the intentional per-corner tilt.
            normal = dr.normalize(mi.Vector3f(.3, 0., .8))
            mu2 = dr.square(dr.dot(normal, ds.d))
            expected = mi.Spectrum(*_VALUES) * 2. * (mu2 if arm == 1 else 1. - mu2)
            si = exported.ray_intersect(mi.Ray3f(ds.p + .01 * ds.n, -ds.n))
            assert dr.all(si.is_valid())
            si.wi = si.to_local(-ds.d)
            si.wavelengths = it.wavelengths
            for value in (e.eval(si), weight * ds.pdf, e.eval_direction(it, ds)):
                dr.assert_allclose(value, expected, atol=5.e-4)
    finally:
        mi.set_variant('cuda_ad_rgb')
    mask.inputs['Blend'].default_value = .7
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()


@pytest.mark.parametrize('case', ['missing', 'wrong', 'extra', 'fresnel', 'linked', 'boolean'])
def test_measured_facing_guards(hsr_cuda_scene, tmp_path, mi_addon, case):
    exporter, scene = hsr_cuda_scene
    owner, emission, layer, mix = _mix_mesh(scene, mi_addon, 1)
    tree = owner.node_tree
    kw = {'mix_input': 1}
    if case == 'missing':
        kw.clear()
    elif case == 'wrong':
        kw['mix_input'] = 2
    elif case == 'extra':
        tree.links.new(emission.outputs[0], mix.inputs[2])
    elif case == 'fresnel':
        tree.links.new(layer.outputs['Fresnel'], mix.inputs[0])
    elif case == 'linked':
        value = tree.nodes.new('ShaderNodeValue')
        tree.links.new(value.outputs[0], layer.inputs['Blend'])
    else:
        kw['mix_input'] = True
    with pytest.raises(import_module(mi_addon + '.convert').ConversionError):
        _convert(exporter, owner, tmp_path / 'lamp.xml', paired=True, **kw)


@pytest.mark.parametrize('width', [1, 4])
@pytest.mark.parametrize('source', ['image', 1, 2])
def test_measured_forward_rays(hsr_cuda_scene, tmp_path, mi_addon, source, width):
    """Area, side, wavelength proposal and local direction must all agree."""
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    xml = tmp_path / 'emitted.xml'
    if source == 'image':
        owner, _, _, _, table = _primary_image(scene, mi_addon, tmp_path)
        converter = _primary_export(exporter, owner, table, xml)
        rgb = ((np.array([1., .5, .25]) + .055) / 1.055) ** 2.4
        values = (rgb * 2. * (64. / 255.)) @ np.array(list(table['primaries'].values()))
    else:
        owner, *_ = _mix_mesh(scene, mi_addon, source)
        converter = _convert(exporter, owner, xml, paired=True, mix_input=source)
        integral = np.trapezoid(2. * np.array(_VALUES), _WAVELENGTHS)
    converter.dict_to_xml(str(xml))
    mi.set_variant('cuda_ad_spectral_1' if width == 1 else 'cuda_ad_spectral')
    try:
        assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
        loaded = mi.load_file(str(xml))
        assert len(loaded.emitters()) == 4
        for e in loaded.emitters():
            ps, area = e.sample_position(0., [.32, .47])
            dr.assert_allclose(area, 3., rtol=1.e-5)
            dr.assert_allclose(ps.pdf * area, 1.)
            for side in (.2, .7):
                u = mi.Float([.01, .16, .21, .39, .62, .85, .98])
                ray, weight = e.sample_ray(0., u, [.32, .47], [side, .37])
                wavelengths = np.asarray(ray.wavelengths).reshape((width, -1))
                radiance = np.asarray(weight / (2. * np.pi * area)).reshape((width, -1))
                if source == 'image':
                    reference = np.interp(wavelengths, _WAVELENGTHS, values, left=0., right=0.)
                    expected = reference * (mi.MI_CIE_MAX - mi.MI_CIE_MIN)
                    np.testing.assert_allclose(radiance, expected, rtol=4.e-5, atol=1.e-5)
                else:
                    normal = dr.normalize(mi.Vector3f(.3, 0., .8))
                    mu2 = float(dr.slice(dr.square(dr.dot(ray.d, normal))))
                    expected = integral * (mu2 if source == 1 else 1. - mu2)
                    np.testing.assert_allclose(radiance, expected, rtol=5.e-4)
    finally:
        mi.set_variant('cuda_ad_rgb')


def _display_mesh(scene, addon, folder, arm):
    import mitsuba as mi

    owner, source, mesh = _mesh(scene, addon)
    uv = mesh.uv_layers.new(name='Display')
    for corner in uv.uv:
        corner.vector = (.5, .5)
    path = folder / 'drive.png'
    mi.Bitmap(np.array([[[255, 0, 0], [0, 255, 128]]], np.uint8)).write(str(path))
    tree = owner.node_tree
    image = tree.nodes.new('ShaderNodeTexImage')
    image.image = bpy.data.images.load(str(path))
    gradient = tree.nodes.new('ShaderNodeTexGradient')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'CONSTANT'
    for e in ramp.color_ramp.elements:
        e.color = (1., .5, .25, 1.)
    tree.links.new(gradient.outputs['Color'], ramp.inputs[0])
    multiply = tree.nodes.new('ShaderNodeMix')
    multiply.data_type = 'RGBA'
    multiply.blend_type = 'MULTIPLY'
    factor, a, b = [s for s in multiply.inputs if s.enabled]
    factor.default_value = 1.
    tree.links.new(ramp.outputs['Color'], a)
    tree.links.new(image.outputs['Color'], b)
    tree.links.new(next(s for s in multiply.outputs if s.enabled), source.inputs['Color'])
    mix = tree.nodes.new('ShaderNodeMixShader')
    mix.inputs[0].default_value = .25
    tree.links.new(source.outputs[0], mix.inputs[arm])
    other = tree.nodes.new('ShaderNodeBsdfDiffuse')
    tree.links.new(other.outputs[0], mix.inputs[3 - arm])
    tree.links.new(mix.outputs[0], tree.get_output_node('CYCLES').inputs['Surface'])
    table = {'quantity': 'radiance', 'reference_strength': .1, 'wavelengths_nm': _WAVELENGTHS,
             'mix_input': arm,
             'primaries': {'r': [1., 0., 0., .1], 'g': [0., 1., 0., .4], 'b': [0., 0., 1., .9]}}
    return owner, table, ramp, image, mix, multiply


@pytest.mark.parametrize('arm', [1, 2])
def test_additive_display(hsr_cuda_scene, tmp_path, mi_addon, arm):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    owner, table, ramp, *_ = _display_mesh(scene, mi_addon, tmp_path, arm)
    xml = tmp_path / 'display.xml'
    converter = _primary_export(exporter, owner, table, xml)
    converter.dict_to_xml(str(xml))
    # Encoded bytes interpolate before decoding. Linear filtering of
    # decoded RGB would instead give .5, .5, .108 in this fixture.
    # Use the actual normalized CUDA fetch as the input to the analytic
    # transfer curve. A nominal .5 can round to 32768/65535.
    raw = mi.load_dict({'type': 'bitmap', 'filename': str(tmp_path / 'drive.png'), 'raw': True})
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f(.5, .5)
    encoded = np.asarray(raw.eval_3(si)).reshape(-1)
    np.testing.assert_allclose(encoded, [.5, .5, 64. / 255.], atol=1. / 65535.)
    rgb = ((encoded.astype(float) + .055) / 1.055) ** 2.4
    expected = (rgb * [1., .5, .25]) @ np.array(list(table['primaries'].values()))
    expected *= 2. * (.75 if arm == 1 else .25)
    mi.set_variant('cuda_ad_spectral')
    try:
        loaded = mi.load_file(str(xml))
        objects = loaded.emitters()
        assert len(objects) == 4
        for emitter in objects:
            it = dr.zeros(mi.Interaction3f)
            it.p = mi.Point3f(0., 0., 2.)
            it.wavelengths = mi.Spectrum(*_WAVELENGTHS)
            ds, weight = emitter.sample_direction(it, [.32, .47])
            for value in (weight * ds.pdf, emitter.eval_direction(it, ds)):
                np.testing.assert_allclose(np.asarray(value).reshape(-1), expected, atol=1.e-5)
    finally:
        mi.set_variant('cuda_ad_rgb')
    ramp.color_ramp.elements[0].position = .25
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()


@pytest.mark.parametrize('case', ['factor', 'arm', 'range', 'mix', 'image', 'mapped', 'muted'])
def test_display_guards(hsr_cuda_scene, tmp_path, mi_addon, case):
    exporter, scene = hsr_cuda_scene
    owner, table, ramp, image, mix, multiply = _display_mesh(scene, mi_addon, tmp_path, 1)
    if case == 'factor':
        mix.inputs[0].default_value = 1.
    elif case == 'arm':
        table['mix_input'] = 2
    elif case == 'range':
        ramp.color_ramp.elements[0].color = (1.1, 0., 0., 1.)
    elif case == 'mix':
        multiply.blend_type = 'ADD'
    elif case == 'image':
        image.image.colorspace_settings.is_data = True
    elif case == 'mapped':
        coord = owner.node_tree.nodes.new('ShaderNodeTexCoord')
        owner.node_tree.links.new(coord.outputs['UV'], image.inputs['Vector'])
    else:
        ramp.mute = True
    with pytest.raises(import_module(mi_addon + '.convert').ConversionError):
        _primary_export(exporter, owner, table, tmp_path / 'display.xml')


@pytest.mark.parametrize('case', ['same', 'opposite', 'near', 'nonlinear'])
def test_generated_linear_screen_axis(hsr_cuda_scene, mi_addon, case):
    from types import SimpleNamespace
    import mitsuba as mi

    coords = import_module(mi_addon + '.convert.export.materials.coordinates')
    x = np.array([0., 1., 1., 0.], np.float32)
    u = x.copy() if case == 'same' else 1. - x
    if case == 'near':
        u[0] = np.nextafter(u[0], np.float32(0.))
    data = SimpleNamespace(
        positions=np.column_stack([2. * x - 1., x, x]),
        uvs=np.column_stack([u, x]),
        loop_vert=np.arange(len(x)),
    )
    source = {'type': 'gradient', 'gradient_type': 'QUADRATIC' if case == 'nonlinear' else 'LINEAR',
              'vector': coords.local_coordinate(generated=True)}
    emitter = {'_texspace': (np.full(3, .5), np.full(3, .5)), 'radiance': source}
    field = coords.emitter_coordinates(emitter, mi.ScalarTransform4f(), data)['radiance']['vector']
    if case == 'same':
        assert field == {'type': 'blender_uv'}
    elif case == 'opposite':
        assert field == {'type': 'math', 'in0': {'type': 'blender_uv'}, 'expr': '1.0 - in[0]'}
    else:
        assert field['type'] == 'math' and field['in0']['channel'] == 'Object'
