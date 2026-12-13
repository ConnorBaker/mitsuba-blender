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
    assert dr.all(dr.isfinite(value) & (value > 0), axis=None)


@pytest.mark.parametrize('textured', [False, True])
def test_tinted_null_color_and_direction(hsr_cuda_scene, tmp_path, textured):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, node = _surface(scene, 'ShaderNodeBsdfTransparent')
    if textured:
        tree = material.node_tree
        coord = tree.nodes.new('ShaderNodeTexCoord')
        tree.links.new(coord.outputs['Generated'], node.inputs['Color'])
        expected = [.625, .7, 1.]
    else:
        expected = [.15, .5, .8]
        node.inputs['Color'].default_value = (*expected, 1.)
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'thindielectric'
    assert params['int_ior'] == params['ext_ior'] == 1
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    bsdf = mi.load_dict(params)
    dr.assert_allclose(bsdf.eval_null(si), expected, atol=1e-5)
    bs, weight = bsdf.sample(mi.BSDFContext(), si, .29, [.1, .3])
    assert dr.all(bs.is_null())
    dr.assert_allclose(bs.wo, -si.wi)
    dr.assert_allclose(weight, expected, atol=1e-5)


@pytest.mark.parametrize('paired,key', [
    (False, 'transparent_tint/Surface'), (True, 'transparent_tint_alpha/Surface'),
])
def test_transparent_tint_loss(hsr_cuda_scene, tmp_path, paired, key):
    exporter, scene = hsr_cuda_scene
    _, node = _surface(scene, 'ShaderNodeBsdfTransparent')
    scene.mitsuba.use_cycles_surface = paired
    scene.render.film_transparent = paired
    node.inputs['Color'].default_value = (.2, .4, .8, 1)
    with pytest.raises(exporter.export_context.ExportLoss) as exc:
        _export(exporter, tmp_path)
    assert exc.value.key == key


def test_transparent_gray_preserves_film_alpha(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, node = _surface(scene, 'ShaderNodeBsdfTransparent')
    scene.render.film_transparent = True
    node.inputs['Color'].default_value = (.3, .3, .3, 1)
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'mask'
    loaded = converter.dict_to_scene()
    dr.assert_allclose(mi.load_dict(params).eval_null(_hit(loaded)), .3, atol=1e-5)


@pytest.mark.parametrize('distribution,roughness', [('GGX', 0.), ('GGX', .5), ('BECKMANN', .5)])
def test_refraction_graph(hsr_cuda_scene, tmp_path, distribution, roughness):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, node = _surface(scene, 'ShaderNodeBsdfRefraction')
    node.distribution = distribution
    node.inputs['Color'].default_value = (.2, .4, .8, 1)
    node.inputs['Roughness'].default_value = roughness
    tree = material.node_tree
    source = tree.nodes.new('ShaderNodeMath')
    source.operation = 'ADD'
    source.inputs[0].default_value = 1.1
    source.inputs[1].default_value = .4
    tree.links.new(source.outputs[0], node.inputs['IOR'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'blender_refraction'
    assert params['distribution'] == distribution.lower()
    assert params['roughness'] == pytest.approx(roughness)
    assert params['ior']['type'] == 'math'
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    shader = mi.load_dict(params)
    sample, value = shader.sample(mi.BSDFContext(), si, .3, [.35, .55])
    dr.assert_allclose(sample.eta, 1.5)
    if roughness == 0.:
        assert dr.all(sample.is_delta() & ~sample.is_null())
        dr.assert_allclose(value, [.2, .4, .8])
    else:
        assert dr.all(~sample.is_delta())
        dr.assert_allclose(sample.sampled_roughness_squared, .5 ** 4)
        dr.assert_allclose(value * sample.pdf, shader.eval(mi.BSDFContext(), si, sample.wo),
                           rtol=5e-5)
    image = mi.render(loaded, spp=2, seed=23)
    assert dr.all(dr.isfinite(image.array), axis=None)
