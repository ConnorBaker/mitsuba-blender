"""Compare exported Fields with the Cycles 5.3.1 curve table construction."""

import numpy as np
import pytest

from test_hsr_render_features import _export, _f12
from test_hsr_surfaces import _surface


def _evaluate(params):
    import drjit as dr
    import mitsuba as mi
    field = mi.load_dict(params)
    si = dr.zeros(mi.SurfaceInteraction3f)
    return np.asarray(field.eval_3(si, True)).reshape(3)


@pytest.mark.parametrize('kind,component', [
    ('ShaderNodeFloatCurve', 'Value'), ('ShaderNodeVectorCurve', 'Vector'),
    ('ShaderNodeRGBCurve', 'Color'),
])
@pytest.mark.parametrize('extend', ['HORIZONTAL', 'EXTRAPOLATED'])
def test_mapping_domain(hsr_cuda_scene, tmp_path, kind, component, extend):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new(kind)
    mapping = node.mapping
    mapping.extend = extend
    curves = mapping.curves
    curves[0].points.new(.25, .125)
    if component == 'Color':
        curves[3].points.new(.5, .25)
    mapping.update()
    factor = .375
    node.inputs[0].default_value = factor
    node.inputs[component].default_value = {
        'Value': 1.25, 'Color': (.25, .5, 1.25, 1.), 'Vector': (-1.25, .5, 1.25),
    }[component]
    tree.links.new(node.outputs[0], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')['base_color']
    assert params['type'] == ('float_curve' if component == 'Value' else 'rgb_curve')
    assert params['extrapolate'] == (extend == 'EXTRAPOLATED')
    count = 1 if component == 'Value' else 3
    assert len(params['table'].split()) == count * 257
    ncurves = count + (component == 'Color')
    lo = min(curves[i].points[0].location[0] for i in range(ncurves))
    hi = max(curves[i].points[-1].location[0] for i in range(ncurves))
    assert (params['min_x'], params['max_x']) == pytest.approx((lo, hi))

    def sample(k, t):
        if component == 'Color':
            t = mapping.evaluate(curves[3], t)
        return mapping.evaluate(curves[k], t)

    def expected(k, value):
        p = (value - lo) * 256 / (hi - lo)
        if extend == 'HORIZONTAL':
            p = min(256., max(0., p))
        i = min(255, max(0, int(p)))
        a = sample(k, lo + (hi - lo) * i / 256)
        b = sample(k, lo + (hi - lo) * (i + 1) / 256)
        return (1 - factor) * value + factor * (a + (p - i) * (b - a))

    value = node.inputs[component].default_value
    if component == 'Value':
        result = [expected(0, value)] * 3
    else:
        result = [expected(k, v) for k, v in enumerate(value[:3])]
    np.testing.assert_allclose(_evaluate(params), result, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('interpolation,output', [
    ('CONSTANT', 'Color'), ('CONSTANT', 'Alpha'), ('EASE', 'Color'),
    ('B_SPLINE', 'Alpha'), ('CARDINAL', 'Color'),
])
def test_ramp_sample_boundaries(hsr_cuda_scene, tmp_path, interpolation, output):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeValToRGB')
    ramp = node.color_ramp
    ramp.interpolation = interpolation
    ramp.elements[0].color = (.2, .4, .6, .15)
    ramp.elements[1].color = (.9, .7, .5, .8)
    ramp.elements.new(.5007).color = (.8, .3, .9, .63)
    node.inputs['Fac'].default_value = .5025
    tree.links.new(node.outputs[output], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')['base_color']
    assert params['type'] == 'color_ramp'
    assert params['output'] == output
    assert len(params['table'].split()) == 4 * 257
    left, right = np.array(ramp.evaluate(.5)), np.array(ramp.evaluate(129 / 256))
    t = 0. if interpolation == 'CONSTANT' else node.inputs['Fac'].default_value * 256 - 128
    rgba = (1. - t) * left + t * right
    expected = rgba[:3] if output == 'Color' else np.full(3, rgba[3])
    np.testing.assert_allclose(_evaluate(params), expected, atol=2e-6)


def test_curve_ramp_chain_xml_and_f12(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, light = _surface(scene, 'ShaderNodeEmission')
    tree = material.node_tree
    curve = tree.nodes.new('ShaderNodeRGBCurve')
    curve.mapping.curves[0].points.new(.5, .25)
    curve.mapping.update()
    curve.inputs['Color'].default_value = (.5, .8, .125, 1.)
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    tree.links.new(curve.outputs['Color'], ramp.inputs['Fac'])
    tree.links.new(ramp.outputs['Color'], light.inputs['Color'])
    light.inputs['Strength'].default_value = 1.
    converter = _export(exporter, tmp_path)
    path = tmp_path / 'curves.xml'
    converter.dict_to_xml(str(path))
    direct = np.asarray(mi.render(converter.dict_to_scene(), spp=2, seed=17))
    xml = np.asarray(mi.render(mi.load_file(str(path)), spp=2, seed=17))
    expected = mi.luminance(mi.Color3f(.25, .8, .125))[0]
    np.testing.assert_allclose(direct[24, 32, :3], expected, atol=2e-5)
    np.testing.assert_allclose(xml, direct, atol=1e-5)
    f12 = _f12(scene, tmp_path / 'curves.exr')
    np.testing.assert_allclose(f12[24, 32, :3], expected, atol=2e-5)
