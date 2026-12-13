"""Blender 5.3 radial tiling and wavelength nodes, through the actual node dispatch."""

import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


@pytest.mark.parametrize('output,expected', [
    ('Segment Coordinates', [.645673692, .915271521, 0.]),
    ('Segment ID', [2.] * 3),
    ('Segment Width', [.964556098] * 3),
    ('Segment Rotation', [4.48798943] * 3),
])
@pytest.mark.parametrize('linked', [False, True])
def test_radial_outputs(hsr_cuda_scene, tmp_path, output, expected, linked):
    import drjit as dr
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeRadialTiling')
    node.normalize = True
    node.inputs['Sides'].default_value = 3.5
    node.inputs['Roundness'].default_value = .5
    point = (.07633538458423672, -.9562324888667759, 0.)
    if linked:
        geo = tree.nodes.new('ShaderNodeNewGeometry')
        tree.links.new(geo.outputs['Position'], node.inputs['Vector'])
    else:
        node.inputs['Vector'].default_value = point[:2]
    tree.links.new(node.outputs[output], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    assert not converter.export_ctx.accepted_losses
    with converter.bound_scene() as loaded:
        assert loaded.shapes()
        field = mi.load_dict(bsdf['base_color'])
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.p = mi.Point3f(*point)
        actual = field.eval_3(si, True)
        dr.assert_allclose(actual, mi.Color3f(*expected), atol=5.e-6)


def test_partial_roundness_guard(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeRadialTiling')
    node.inputs['Sides'].default_value = 2.
    node.inputs['Roundness'].default_value = .5
    tree.links.new(node.outputs['Segment Coordinates'], shader.inputs['Base Color'])
    with pytest.raises(exporter.export_context.ExportLoss, match='partially rounded'):
        _export(exporter, tmp_path)
    tree.links.new(node.outputs['Segment ID'], shader.inputs['Base Color'])
    _export(exporter, tmp_path / 'id')


@pytest.mark.parametrize('linked', [True, False])
def test_wavelength_working_space(hsr_cuda_scene, tmp_path, linked):
    import drjit as dr
    import mitsuba as mi
    from mathutils import Color

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeWavelength')
    if linked:
        geo = tree.nodes.new('ShaderNodeNewGeometry')
        tree.links.new(geo.outputs['Position'], node.inputs['Wavelength'])
    else:
        node.inputs['Wavelength'].default_value = 522.25
    tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')['base_color']
    with converter.bound_scene() as loaded:
        assert loaded.shapes()
        field = mi.load_dict(params)
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.p = mi.Point3f(522.25)
        rgb = Color((.0841350332, .74744004, .0687949806)).from_xyz_d65_to_scene_linear()
        expected = mi.Color3f(*(max(0., v / 2.52) for v in rgb))
        dr.assert_allclose(field.eval_3(si, True), expected, atol=2.e-6)
