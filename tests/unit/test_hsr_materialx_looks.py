"""Choose an external surface by a MaterialX geometry binding."""

import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def test_materialx_look_and_geometry(hsr_cuda_scene, tmp_path):
    import MaterialX as mx

    exporter, scene = hsr_cuda_scene
    mat, _ = _surface(scene)
    path = tmp_path / 'looks.mtlx'
    doc = mx.createDocument()
    for look, name, weight in [('Day', 'Chrome', .75), ('Night', 'Paint', .25)]:
        shader = doc.addNode('open_pbr_surface', name + 'Surface', 'surfaceshader')
        shader.setInputValue('base_weight', weight)
        doc.addMaterialNode(name, shader)
        doc.addLook(look).addMaterialAssign('Trim', name).setGeom('/Body/Trim')
    mx.writeToXmlFile(doc, str(path))

    settings = mat.mitsuba
    settings.materialx_file = str(path)
    settings.materialx_geometry = '/Body/Trim/Handle'
    with pytest.raises(exporter.export_context.ExportLoss, match='one MaterialX look'):
        _export(exporter, tmp_path / 'ambiguous')
    for look, expected in [('Night', .25), ('Day', .75)]:
        settings.materialx_look = look
        converter = _export(exporter, tmp_path / look)
        params = converter.export_ctx.data_get('mat-Surface')
        assert params['type'] == 'open_pbr_surface'
        assert params['base_weight'] == pytest.approx(expected)
        assert converter.dict_to_scene() is not None
    settings.materialx_material = 'Paint'
    with pytest.raises(exporter.export_context.ExportLoss, match='or by geometry'):
        _export(exporter, tmp_path / 'conflicting')
