"""Shader graph calculations against the paired CUDA renderer."""

import pytest

from test_hsr_material_fields import _hit
from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


@pytest.mark.parametrize('operation,values,clamp,expected', [
    ('PINGPONG', (.25, 1), True, .25),
    ('PINGPONG', (-.25, 1), False, .25),
    ('PINGPONG', (3, 0), False, 0),
    ('WRAP', (-2.25, 1, 0), True, .75),
    ('SMOOTH_MIN', (.4, .4, .6), False, .3),
    ('SMOOTH_MAX', (.4, .4, .6), False, .5),
    ('SMOOTH_MAX', (-.8, -.5, 0), True, 0),
    ('ROUND', (-1.5,), False, -1),
    ('SNAP', (1.2, 0), False, 0),
    ('COMPARE', (0, 1e-8, 0), False, 1),
    ('LOGARITHM', (8, 1), False, 0),
    ('POWER', (-2, -3), False, -.125),
    ('POWER', (-2, .5), False, 0),
    ('POWER', (0, 0), False, 1),
])
def test_math_node(hsr_cuda_scene, tmp_path, operation, values, clamp, expected):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    tree = material.node_tree
    node = tree.nodes.new('ShaderNodeMath')
    node.operation = operation
    node.use_clamp = clamp
    for socket, value in zip(node.inputs, values):
        socket.default_value = value
    tree.links.new(node.outputs[0], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    field = mi.load_dict(converter.export_ctx.data_get('mat-Surface')['base_color'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    dr.assert_allclose(field.eval_3(si, True), expected, atol=1e-6)
    dr.assert_allclose(field.eval_1(si, True), expected, atol=1e-6)


@pytest.mark.parametrize('kind', ['color', 'vector'])
def test_math_input_conversion_before_power(hsr_cuda_scene, tmp_path, kind):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    tree = material.node_tree
    node = tree.nodes.new('ShaderNodeMath')
    node.operation = 'POWER'
    node.inputs[1].default_value = 2
    if kind == 'color':
        source = tree.nodes.new('ShaderNodeCombineColor')
        for socket, value in zip(source.inputs, (.3, .1, .8)):
            socket.default_value = value
        link = source.outputs[0]
        expected = mi.luminance(mi.Color3f(.3, .1, .8))
    else:
        source = tree.nodes.new('ShaderNodeNewGeometry')
        link = source.outputs['Position']
        expected = (.25 + .4 + 1) / 3
    tree.links.new(link, node.inputs[0])
    tree.links.new(node.outputs[0], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    field = mi.load_dict(converter.export_ctx.data_get('mat-Surface')['base_color'])
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    dr.assert_allclose(field.eval_3(si, True), expected ** 2, atol=1e-6)
    dr.assert_allclose(field.eval_1(si, True), expected ** 2, atol=1e-6)


@pytest.mark.parametrize('textured', [False, True])
def test_diffuse_uses_compensated_rough_lobe(hsr_cuda_scene, tmp_path, textured):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, node = _surface(scene, 'ShaderNodeBsdfDiffuse')
    node.inputs['Color'].default_value = (.2, .4, .8, 1)
    node.inputs['Roughness'].default_value = .6
    if textured:
        tree = material.node_tree
        source = tree.nodes.new('ShaderNodeMath')
        source.operation = 'ADD'
        source.inputs[0].default_value = .4
        source.inputs[1].default_value = .2
        tree.links.new(source.outputs[0], node.inputs['Roughness'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'blender_principled'
    assert params['spec_ior_level'] == 0. and params['two_sided']
    assert isinstance(params['diffuse_roughness'], dict) == textured
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    shader = mi.load_dict(params)
    value, pdf = shader.eval_pdf(mi.BSDFContext(), si, si.wi, True)
    dr.assert_allclose(pdf, dr.inv_pi, atol=1e-6)
    assert dr.all(dr.isfinite(value)) and dr.all(value > 0)
