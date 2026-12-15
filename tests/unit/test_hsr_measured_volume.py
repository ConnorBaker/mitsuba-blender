"""Check the exact-material measured volume override with real Blender nodes."""

from importlib import import_module

import bpy
import numpy as np
import pytest


_WAVELENGTHS = (420., 505., 618., 704.)
_SCATTERING = (0., 20., 0., 15.)
_EXTINCTION = (0., 40., 80., 50.)
_DATA = {'wavelengths_nm': _WAVELENGTHS, 'sigma_s': _SCATTERING,
         'sigma_t': _EXTINCTION, 'g': .25}


def _volume(compat, owner, node_name='ShaderNodeVolumeCoefficients'):
    tree = compat.ensure_node_tree(owner)
    tree.nodes.clear()
    node = tree.nodes.new(node_name)
    output = tree.nodes.new('ShaderNodeOutputWorld' if isinstance(owner, bpy.types.World)
                            else 'ShaderNodeOutputMaterial')
    tree.links.new(node.outputs[0], output.inputs['Volume'])
    return node, output


@pytest.fixture
def measured_scene(hsr_cuda_scene, mi_addon):
    exporter, scene = hsr_cuda_scene
    compat = import_module(mi_addon + '.compat')
    cube = bpy.data.objects['Cube']
    material = bpy.data.materials.new('Measured')
    cube.data.materials.clear()
    cube.data.materials.append(material)
    node, output = _volume(compat, material)
    node.inputs['Absorption Coefficients'].default_value = (.2, .3, .1)
    scene.render.engine = 'MITSUBA'
    scene.mitsuba.use_cycles_path = False
    scene.mitsuba.active_integrator = 'volpathmis'
    bpy.data.objects['Light'].hide_render = True
    return exporter, scene, compat, cube, material, node, output


def _convert(case, directory, **options):
    exporter, _, _, _, material, _, _ = case
    configuration = {'render': True, 'fail_on_scene_loss': True, 'reconstruct_rgb_spectra': True,
                     'measured_media': {material: _DATA}, 'scene_units_per_meter': 100.}
    converter = exporter.SceneConverter(**{**configuration, **options})
    converter.set_path(str(directory / 'scene.xml'))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter


def test_measured_export_scale_and_round_trip(measured_scene, tmp_path):
    import mitsuba as mi

    converter = _convert(measured_scene, tmp_path)
    entries = converter.export_ctx.scene_data
    boundary, = [item for item in entries.values() if isinstance(item, dict) and 'interior' in item]
    medium = entries[boundary['interior']['id']]
    assert medium['scale'] == pytest.approx(.8)
    assert medium['phase'] == {'type': 'hg', 'g': .25}
    assert entries[boundary['bsdf']['id']]['type'] == 'null'
    with pytest.raises(ValueError, match='cuda_ad_spectral'):
        converter.dict_to_scene()

    path = tmp_path / 'scene.xml'
    converter.dict_to_xml(str(path))
    mi.set_variant('cuda_ad_spectral')
    try:
        for loaded in (converter.dict_to_scene(), mi.load_file(str(path))):
            shape, = loaded.shapes()
            receiver = mi.MediumInteraction3f()
            receiver.wavelengths = mi.Spectrum(*_WAVELENGTHS)
            sigma_s, _, sigma_t = shape.interior_medium().get_scattering_coefficients(receiver)
            np.testing.assert_allclose(np.array(sigma_s).reshape(-1),
                                       np.array(_SCATTERING) / 100., atol=1e-6)
            np.testing.assert_allclose(np.array(sigma_t).reshape(-1),
                                       np.array(_EXTINCTION) / 100., atol=1e-6)
    finally:
        mi.set_variant('cuda_ad_rgb')


@pytest.mark.parametrize('field', ['reconstruct_rgb_spectra', 'scene_units_per_meter', 'measured_media'])
def test_measured_conversion_cannot_change_after_export(measured_scene, tmp_path, field):
    converter = _convert(measured_scene, tmp_path)
    if field == 'measured_media':
        owner, = converter.measured_media
        converter.measured_media[owner] = dict(_DATA, g=-.25)
    else:
        setattr(converter, field, False if field == 'reconstruct_rgb_spectra' else 10.)
    with pytest.raises(ValueError, match='Repeat scene_to_dict'):
        converter.scene_dict()


def test_measured_override_matches_material_identity(measured_scene, tmp_path):
    _, scene, compat, _, material, _, _ = measured_scene
    bpy.ops.mesh.primitive_cube_add(location=(5., 0., 0.))
    other = bpy.data.materials.new('Measured alias')
    bpy.context.object.data.materials.append(other)
    _volume(compat, other, 'ShaderNodeVolumeAbsorption')
    converter = _convert(measured_scene, tmp_path)
    media = [item for item in converter.export_ctx.scene_data.values()
             if isinstance(item, dict) and item.get('type') == 'homogeneous']
    assert sum(item.get('scale') == .8 for item in media) == 1
    assert material is not other
    assert scene.mitsuba.active_integrator == 'volpathmis'


@pytest.mark.parametrize('case,error', [
    ('name', 'original Material'), ('layer_override', 'ambiguous'),
    ('unused', 'were not exported'), ('shader', 'Volume Coefficients'),
    ('emission', 'without emission'), ('world', 'world volume'),
    ('integrator', 'require volpathmis'), ('zero_units', 'units per metre'),
    ('rgb_intent', 'opt-in spectral'), ('overlap', 'overlap with volume'),
])
def test_measured_override_refusals(measured_scene, tmp_path, case, error):
    _, scene, compat, cube, material, node, _ = measured_scene
    options = {}
    if case == 'name':
        options['measured_media'] = {material.name: _DATA}
    elif case == 'layer_override':
        bpy.context.view_layer.material_override = material
    elif case == 'unused':
        cube.data.materials.clear()
    elif case == 'shader':
        _volume(compat, material, 'ShaderNodeVolumeScatter')
    elif case == 'emission':
        node.inputs['Emission Coefficients'].default_value = (1., 0., 0.)
    elif case == 'world':
        _volume(compat, scene.world, 'ShaderNodeVolumeScatter')
    elif case == 'integrator':
        scene.mitsuba.active_integrator = 'volpath'
    elif case == 'zero_units':
        options['scene_units_per_meter'] = 0.
    elif case == 'rgb_intent':
        options['reconstruct_rgb_spectra'] = False
    elif case == 'overlap':
        bpy.ops.mesh.primitive_cube_add(location=(.25, 0., 0.))
        bpy.context.object.data.materials.append(material)

    with pytest.raises(Exception, match=error):
        _convert(measured_scene, tmp_path, **options)


def test_measured_override_rejects_polarized_variant(measured_scene, tmp_path):
    import mitsuba as mi

    mi.set_variant('cuda_ad_spectral_polarized')
    try:
        with pytest.raises(Exception, match='CUDA RGB or spectral'):
            _convert(measured_scene, tmp_path)
    finally:
        mi.set_variant('cuda_ad_rgb')


def test_measured_and_spectral_materialx_coexist(measured_scene, tmp_path):
    import MaterialX as mx
    import drjit as dr
    import mitsuba as mi

    _, _, compat, _, _, _, _ = measured_scene
    bpy.ops.mesh.primitive_cube_add(location=(5., 0., 0.))
    material = bpy.data.materials.new('MaterialX Spectral Glass')
    compat.ensure_node_tree(material)
    bpy.context.object.data.materials.append(material)

    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Glass', 'surfaceshader')
    shader.setInputValue('transmission_weight', 1.)
    shader.setInputValue('transmission_depth', 2.)
    shader.setInputValue('transmission_color', mx.Color3(.35, .55, .8), 'color3')
    shader.setInputValue('specular_ior', 1.)
    shader.setInputValue('specular_roughness', 0.)
    doc.addMaterialNode('Block', shader)
    look = doc.addLook('TestLook')
    assign = look.addMaterialAssign('GlassAssign', 'Block')
    assign.setGeom('/Solid')
    path = tmp_path / 'solid.mtlx'
    mx.writeToXmlFile(doc, str(path))
    settings = material.mitsuba
    settings.materialx_file = str(path)
    settings.materialx_geometry = '/Solid'
    settings.materialx_look = 'TestLook'
    settings.materialx_units_per_meter = 100.

    converter = _convert(measured_scene, tmp_path)
    target = tmp_path / 'scene.xml'
    converter.dict_to_xml(str(target))
    entries = converter.export_ctx.scene_data
    boundaries = [v for v in entries.values() if isinstance(v, dict) and 'interior' in v]
    assert len(boundaries) == 2
    assert boundaries[0]['interior'] != boundaries[1]['interior']
    glass, = [v for v in entries.values() if isinstance(v, dict) and v.get('type') == 'open_pbr_surface']
    assert glass['transmission_color'] == 1.

    mi.set_variant('cuda_ad_spectral')
    try:
        loaded = mi.load_file(str(target))
        media = [shape.interior_medium() for shape in loaded.shapes()]
        receiver = mi.MediumInteraction3f()
        receiver.wavelengths = mi.Spectrum(*_WAVELENGTHS)
        magnitudes = [medium.get_scattering_coefficients(receiver) for medium in media]
        sc, _, st = next(entry for entry in magnitudes if dr.all(entry[0] == 0.))
        point = dr.zeros(mi.SurfaceInteraction3f)
        point.wavelengths = receiver.wavelengths
        color = mi.load_dict({'type': 'srgb', 'color': mi.ScalarColor3f(.35, .55, .8)})
        dr.assert_allclose(dr.exp(-2. * st), color.eval(point), atol=2e-6)
        dr.assert_allclose(sc, 0., atol=1e-7)
    finally:
        mi.set_variant('cuda_ad_rgb')
