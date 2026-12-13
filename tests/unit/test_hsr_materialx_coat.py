"""Explicit opaque OpenPBR coating for external Blender material assets."""

import numpy as np
import pytest
from test_hsr_media import fog
from test_hsr_render_features import _export, _f12
from test_hsr_surfaces import _surface


def test_external_opaque_coat(hsr_cuda_scene, tmp_path):
    import MaterialX as mx

    exporter, scene = hsr_cuda_scene
    mat, _ = _surface(scene)
    settings = mat.mitsuba
    path = tmp_path / 'coated.mtlx'
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Coating', 'surfaceshader')
    doc.addMaterialNode('Panel', shader)
    for key, value in [('coat_weight', .5), ('coat_roughness_anisotropy', .6),
                       ('coat_darkening', .25), ('coat_roughness', .3)]:
        shader.setInputValue(key, value)
    mx.writeToXmlFile(doc, str(path))
    settings.materialx_file = str(path)
    with pytest.raises(exporter.export_context.ExportLoss, match='layer_model'):
        _export(exporter, tmp_path / 'no-opt-in')
    settings.use_openpbr_coat = True
    converter = _export(exporter, tmp_path / 'opaque')
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['layer_model'] == 'openpbr_coat'
    assert params['coat_roughness_anisotropy'] == pytest.approx(.6)
    assert params['coat_darkening'] == pytest.approx(.25)
    with converter.bound_scene() as loaded:
        assert len(loaded.shapes()) > 0
    settings.use_cycles_layers = True
    with pytest.raises(exporter.export_context.ExportLoss, match='only one coating model'):
        _export(exporter, tmp_path / 'conflict')


def test_openpbr_fuzz_furnace(fog, tmp_path):
    """Black fuzz over a white diffuse receiver, seen at normal incidence."""
    import MaterialX as mx
    import mitsuba as mi

    exporter, scene, _, _ = fog
    material, _ = _surface(scene)
    settings = material.mitsuba
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Fuzz', 'surfaceshader')
    doc.addMaterialNode('Velvet', shader)
    shader.setInputValue('base_color', mx.Color3(1., 1., 1.))
    shader.setInputValue('specular_weight', 0.)
    shader.setInputValue('fuzz_weight', 1.)
    shader.setInputValue('fuzz_color', mx.Color3(0., 0., 0.))
    shader.setInputValue('fuzz_roughness', 1.)
    path = tmp_path / 'velvet.mtlx'
    mx.writeToXmlFile(doc, str(path))
    settings.materialx_file = str(path)
    scene.mitsuba.use_cycles_path = False
    scene.mitsuba.active_integrator = 'path'
    scene.camera.data.mitsuba.samplers.independent.sample_count = 64
    with pytest.raises(exporter.export_context.ExportLoss, match='Fuzz.*layer_model'):
        _export(exporter, tmp_path / 'unspecified')
    settings.use_openpbr_coat = True
    converter = _export(exporter, tmp_path / 'velvet')
    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    direct = np.asarray(mi.render(converter.dict_to_scene(), spp=64, seed=187))
    f12 = _f12(scene, tmp_path / 'velvet.exr')
    # OpenPBR volume LTC fit, cos(theta) = roughness = 1. The reflected
    # fuzz lobe is black, so only the attenuated base remains.
    for result in (direct, f12):
        np.testing.assert_allclose(result[..., :3].mean((0, 1)), 1. - .34187, atol=.014)
