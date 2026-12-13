"""Explicit opaque OpenPBR coating for external Blender material assets."""

import pytest
from test_hsr_render_features import _export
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
