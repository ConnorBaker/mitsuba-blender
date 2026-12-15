"""A smooth OpenPBR pane is a thin dielectric with no volume boundary."""

import pytest

from test_hsr_material_fields import _hit
from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface


def test_materialx_thin_window(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import MaterialX as mx
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    material, _ = _surface(scene)
    source = tmp_path / 'window.mtlx'
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Glass', 'surfaceshader')
    doc.addMaterialNode('Pane', shader)
    shader.setInputValue('geometry_thin_walled', True)
    shader.setInputValue('transmission_weight', 1.)
    shader.setInputValue('transmission_color', mx.Color3(.2, .5, .7))
    shader.setInputValue('specular_ior', 1.5)
    shader.setInputValue('specular_roughness', 0.)
    mx.writeToXmlFile(doc, str(source))
    material.mitsuba.materialx_file = str(source)
    converter = _export(exporter, tmp_path / 'resources')
    assert converter.export_ctx.data_get('mat-Surface')['type'] == 'thindielectric'
    panel, = _nodes(converter, 'packed')
    assert 'interior' not in panel
    xml = tmp_path / 'resources' / 'window.xml'
    converter.dict_to_xml(str(xml))
    for loaded in (converter.dict_to_scene(), mi.load_file(str(xml))):
        si = _hit(loaded)
        # At normal incidence R=.04 per boundary. Every internal round
        # trip picks up two additional absorption factors.
        tint = mi.Color3f(.2, .5, .7)
        expected = tint * (.96**2) / (1. - dr.square(.04 * tint))
        dr.assert_allclose(si.bsdf().eval_null(si), expected, atol=2.e-6)
    shader.setInputValue('specular_roughness', .2)
    mx.writeToXmlFile(doc, str(source))
    with pytest.raises(exporter.export_context.ExportLoss, match='specular_roughness'):
        _export(exporter, tmp_path / 'rough')


def test_materialx_spectral_boundary(hsr_cuda_scene, tmp_path):
    import MaterialX as mx
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, _ = _surface(scene)
    source = tmp_path / 'surface.mtlx'
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Plastic', 'surfaceshader')
    doc.addMaterialNode('Sample', shader)
    checker = doc.addNode('checkerboard', 'Pattern', 'color3')
    checker.setInputValue('color1', mx.Color3(.2, .3, .1))
    checker.setInputValue('color2', mx.Color3(.8, .4, .3))
    shader.setConnectedNode('base_color', checker)
    mx.writeToXmlFile(doc, str(source))
    material.mitsuba.materialx_file = str(source)
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True,
                                        reconstruct_rgb_spectra=True)
    resources = tmp_path / 'resources'
    _export(exporter, resources, converter=converter)
    graph = converter.scene_dict()['mat-Surface']['base_color']
    assert graph['type'] == 'blender_rgb_reflectance'
    assert graph['color']['type'] == 'math'
    xml = resources / 'scene.xml'
    converter.dict_to_xml(str(xml))
    assert 'blender_rgb_reflectance' in xml.read_text()
    assert mi.variant() == 'cuda_ad_rgb'
    converter.reconstruct_rgb_spectra = False
    with pytest.raises(ValueError, match='before scene_to_dict'):
        converter.scene_dict()
    _export(exporter, tmp_path / 'rgb', converter=converter)
    assert converter.scene_dict()['mat-Surface']['base_color']['type'] == 'math'
