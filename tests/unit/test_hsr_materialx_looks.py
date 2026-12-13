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


def test_named_group_preserves_geometry_resources(hsr_cuda_scene, tmp_path):
    import bpy
    import MaterialX as mx
    import mitsuba as mi
    import numpy as np

    exporter, scene = hsr_cuda_scene
    mat, _ = _surface(scene)
    path = tmp_path / 'parts.mtlx'
    doc = mx.createDocument()
    fallback = doc.addNode('open_pbr_surface', 'Plain', 'surfaceshader')
    doc.addMaterialNode('Base', fallback)
    base = doc.addLook('Day')
    base.addMaterialAssign('Main', 'Base').setGeom('/Asset')
    image = doc.addNode('image', 'Texture', 'color3')
    image.setInputValue('file', '<part>.exr', 'filename')
    image.setColorSpace('lin_rec709')
    painted = doc.addNode('open_pbr_surface', 'Painted', 'surfaceshader')
    painted.setConnectedNode('base_color', image)
    doc.addMaterialNode('Color', painted)
    night = doc.addLook('Night')
    night.setInheritsFrom(base)
    night.addMaterialAssign('Override', 'Color').setGeom('/Asset')
    group = doc.addLookGroup('Lighting')
    group.setLooks('Day, Night')
    group.setAttribute('default', 'Night')

    cube = bpy.data.objects['Cube']
    other = cube.copy()
    other.data = cube.data.copy()
    other.location.x += 3.
    scene.collection.objects.link(other)
    second = mat.copy()
    second.name = 'Other'
    other.data.materials[0] = second
    for material, part, value in ((mat, 'Right', .2), (second, 'Left', .7)):
        geom = '/Asset/' + part
        doc.addGeomInfo('Info' + part, geom).addToken('part').setValueString(part)
        source = tmp_path / (part + '.exr')
        mi.Bitmap(np.full((4, 4, 3), value, np.float32)).write(str(source))
        settings = material.mitsuba
        settings.materialx_file = str(path)
        settings.materialx_geometry = geom
        settings.materialx_look = 'Lighting'
    mx.writeToXmlFile(doc, str(path))
    target = tmp_path / 'export'
    converter = _export(exporter, target)
    for material, part in ((mat, 'Right'), (second, 'Left')):
        surface = converter.export_ctx.data_get('mat-' + material.name)
        texture = target / surface['base_color']['filename']
        assert texture.read_bytes() == (tmp_path / (part + '.exr')).read_bytes()
    assert len(list((target / 'textures').iterdir())) == 2
    assert converter.dict_to_scene() is not None
