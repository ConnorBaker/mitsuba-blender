"""Blender 5.3.1 RNA sockets and paired CUDA expressions for color and vector math."""

import numpy as np
import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _input(node, identifier):
    return next(s for s in node.inputs if s.identifier == identifier)


def _check(exporter, folder, tree, shader, output, expected):
    import drjit as dr
    import mitsuba as mi

    tree.links.new(output, shader.inputs['Base Color'])
    converter = _export(exporter, folder)
    params = converter.export_ctx.data_get('mat-Surface')['base_color']
    field = mi.load_dict(params)
    rgb = np.asarray(field.eval_3(dr.zeros(mi.SurfaceInteraction3f), True)).reshape(3)
    np.testing.assert_allclose(rgb, expected, atol=2e-6, rtol=1e-5)


# Reference values for the inputs below from Blender 5.3.1's
# intern/cycles/kernel/svm/color_util.h::svm_mix.
@pytest.mark.parametrize('mode,expected', [
    ('MIX', (.35, .7, .65)), ('ADD', (.45, .9, .95)),
    ('MULTIPLY', (.15, .4, .51)), ('SUBTRACT', (-.05, -.1, .25)),
    ('SCREEN', (.4, .7, .74)), ('DIVIDE', (.3, .4, .7285715)),
    ('DIFFERENCE', (.25, .5, .35)), ('DARKEN', (.2, .4, .6)),
    ('LIGHTEN', (.35, .7, .65)), ('OVERLAY', (.2, .6, .68)),
    ('DODGE', (.2666667, .8, .923077)), ('BURN', (0., .4, .5294118)),
    ('HUE', (.2, .5, .48)), ('SATURATION', (.25, .425, .6)),
    ('VALUE', (.2666667, .5333333, .8)), ('COLOR', (.25, .5, .51)),
    ('SOFT_LIGHT', (.2, .52, .648)), ('LINEAR_LIGHT', (.2, .9, .8)),
    ('EXCLUSION', (.35, .5, .53)),
])
def test_color_blends(hsr_cuda_scene, tmp_path, mode, expected):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeMix')
    node.data_type = 'RGBA'
    node.blend_type = mode
    node.clamp_result = False
    _input(node, 'A_Color').default_value = (.2, .4, .6, 1.)
    _input(node, 'B_Color').default_value = (.5, 1., .7, 1.)
    _input(node, 'Factor_Float').default_value = .5
    output = next(s for s in node.outputs if s.identifier == 'Result_Color')
    _check(exporter, tmp_path, tree, shader, output, expected)


@pytest.mark.parametrize('mode', ['COLOR', 'HUE'])
def test_gray_second_input_keeps_legacy_color(hsr_cuda_scene, tmp_path, mode):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeMixRGB')
    node.blend_type = mode
    node.use_clamp = True
    node.inputs[0].default_value = .85
    node.inputs[1].default_value = (.2, .4, .6, 1.)
    node.inputs[2].default_value = (.65, .65, .65, 1.)
    _check(exporter, tmp_path, tree, shader, node.outputs[0], (.2, .4, .6))


@pytest.mark.parametrize('uniform', [True, False])
def test_vector_mix_factors(hsr_cuda_scene, tmp_path, uniform):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeMix')
    node.data_type = 'VECTOR'
    node.factor_mode = 'UNIFORM' if uniform else 'NON_UNIFORM'
    node.clamp_factor = True
    _input(node, 'A_Vector').default_value = (-2., 1., 1.)
    _input(node, 'B_Vector').default_value = (2., 3., -2.)
    if uniform:
        source = tree.nodes.new('ShaderNodeCombineColor')
        for s, v in zip(source.inputs, (.3, .1, .8)):
            s.default_value = v
        tree.links.new(source.outputs[0], _input(node, 'Factor_Float'))
        t = mi.luminance(mi.Color3f(.3, .1, .8))[0]
        expected = (-2 + 4 * t, 1 + 2 * t, 1 - 3 * t)
    else:
        _input(node, 'Factor_Vector').default_value = (0., .4, 1.)
        expected = (-2., 1.8, -2.)
    output = next(s for s in node.outputs if s.identifier == 'Result_Vector')
    _check(exporter, tmp_path, tree, shader, output, expected)


@pytest.mark.parametrize('operation,vectors,scale,expected', [
    ('PROJECT', [(1, 2, 3), (0, 2, 0)], 1., (0, 2, 0)),
    ('PROJECT', [(1, 2, 3), (0, 0, 0)], 1., (0, 0, 0)),
    ('REFLECT', [(1, 2, 3), (0, 0, -2)], 1., (1, 2, -3)),
    ('SCALE', [(.5, -1, 2)], .25, (.125, -.25, .5)),
    ('REFRACT', [(.6, 0, -.8), (0, 0, 2)], .5, (.3, 0, -np.sqrt(.91))),
    ('REFRACT', [(.8, 0, -.6), (0, 0, 2)], 2., (0, 0, 0)),
    ('FACEFORWARD', [(1, 2, 3), (0, 1, 0), (0, .5, 1)], 1., (-1, -2, -3)),
    ('POWER', [(-2, -3, 0), (-3, .5, 0)], 1., (-.125, 0, 1)),
    ('SIGN', [(-.5, 2.2, 0)], 1., (-1, 1, 0)),
    ('ROUND', [(-1.5, 1.5, .1)], 1., (-1, 2, 0)),
    ('SNAP', [(-.3, 1.25, .8), (.25, .5, 0)], 1., (-.5, 1, 0)),
    ('WRAP', [(-.4, .5, 1.5), (1, 1, 1), (0, 1, -1)], 1., (.6, 1, -.5)),
])
def test_vector_operations(hsr_cuda_scene, tmp_path, operation, vectors, scale, expected):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeVectorMath')
    node.operation = operation
    for s, v in zip(node.inputs, vectors):
        s.default_value = v
    # node_shader_update_vector_math only enables the float socket for
    # Scale and Refract. Blender 5.3 skips disabled sockets in name lookups.
    if operation in {'SCALE', 'REFRACT'}:
        node.inputs['Scale'].default_value = scale
    _check(exporter, tmp_path, tree, shader, node.outputs['Vector'], expected)


@pytest.mark.parametrize('mode', ['LINEAR', 'STEPPED', 'SMOOTHSTEP', 'SMOOTHERSTEP'])
def test_vector_ranges(hsr_cuda_scene, tmp_path, mode):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeMapRange')
    node.data_type = 'FLOAT_VECTOR'
    node.interpolation_type = mode
    _input(node, 'Vector').default_value = (.5, .7, 1.)
    for key, value in [('From_Min', (0, 2, 1)), ('From_Max', (2, 0, 1)),
                       ('To_Min', (0, 2, 4)), ('To_Max', (2, -2, 6)), ('Steps', (3, 4, 0))]:
        _input(node, key + '_FLOAT3').default_value = value
    p = np.array([.25, .65, 0.])
    if mode == 'STEPPED':
        p = np.array([1 / 3, 3 / 4, 0])
    elif mode == 'SMOOTHSTEP':
        p = p**2 * (3 - 2 * p)
    elif mode == 'SMOOTHERSTEP':
        p = p**3 * (10 + p * (6 * p - 15))
    expected = [0., 2., 4.] + p * [2., -4., 2.]
    _check(exporter, tmp_path, tree, shader, node.outputs['Vector'], expected)


@pytest.mark.parametrize('clamp,expected', [(True, 2.), (False, 0.)])
def test_zero_scalar_range(hsr_cuda_scene, tmp_path, clamp, expected):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeMapRange')
    node.clamp = clamp
    for socket, value in zip(node.inputs, (3., 1., 1., 2., 4.)):
        socket.default_value = value
    _check(exporter, tmp_path, tree, shader, node.outputs[0], expected)


@pytest.mark.parametrize('gamma,expected', [(0., (1., 1., 1.)), (.5, (-.5, 0., .5))])
def test_signed_gamma(hsr_cuda_scene, tmp_path, gamma, expected):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    v = tree.nodes.new('ShaderNodeCombineXYZ')
    for socket, value in zip(v.inputs, (-.5, 0., .25)):
        socket.default_value = value
    node = tree.nodes.new('ShaderNodeGamma')
    tree.links.new(v.outputs['Vector'], node.inputs['Color'])
    node.inputs['Gamma'].default_value = gamma
    _check(exporter, tmp_path, tree, shader, node.outputs[0], expected)
