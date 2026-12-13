"""Surface IOR fields survive Blender direct and XML conversion."""

import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _configure(scene, path, standard=False):
    import MaterialX as mx

    mat, _ = _surface(scene)
    doc = mx.createDocument()
    category = 'standard_surface' if standard else 'open_pbr_surface'
    shader = doc.addNode(category, 'Shader', 'surfaceshader')
    doc.addMaterialNode('Glass', shader)
    uv = doc.addNode('texcoord', 'UV', 'vector2')
    index = doc.addNode('add', 'Index', 'float')
    index.setInputValue('in2', 1.)
    for i in range(2):
        component = doc.addNode('extract', 'Coord' + str(i), 'float')
        component.setConnectedNode('in', uv)
        component.setInputValue('index', i, 'integer')
        if i:
            shader.setConnectedNode('specular' if standard else 'specular_weight', component)
        else:
            index.setConnectedNode('in1', component)
    shader.setConnectedNode('specular_IOR' if standard else 'specular_ior', index)
    shader.setInputValue('transmission' if standard else 'transmission_weight', 1.)
    mx.writeToXmlFile(doc, str(path))
    mat.mitsuba.materialx_file = str(path)
    mat.mitsuba.translate_standard_surface = standard


@pytest.mark.parametrize('standard', [True, False])
def test_bound_indices(hsr_cuda_scene, tmp_path, standard):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _configure(scene, tmp_path / 'glass.mtlx', standard)
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'open_pbr_surface'
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wi = mi.Vector3f(0., 0., 1.)
    si.uv = mi.Point2f(.5, .25)
    # F0 = ((1.5 - 1)/(1.5 + 1))² * .25, giving adjusted eta = 11/9.
    dr.assert_allclose(mi.load_dict(params).fetch_attributes(si, True).eta, 11. / 9.)
    xml = tmp_path / 'glass.xml'
    converter.dict_to_xml(str(xml))
    assert converter.dict_to_scene() is not None
    assert mi.load_file(str(xml)) is not None


def test_legacy_renderer_refused(hsr_cuda_scene, tmp_path, monkeypatch):
    from mitsuba.python.ad.bsdfs.openpbr import OpenPBRSurface

    exporter, scene = hsr_cuda_scene
    _configure(scene, tmp_path / 'glass.mtlx')
    monkeypatch.delattr(OpenPBRSurface, 'supports_spatial_indices')
    with pytest.raises(exporter.export_context.ExportLoss, match='spatial and matched') as error:
        _export(exporter, tmp_path)
    assert error.value.key == 'materialx_surface'
