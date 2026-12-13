"""Blender 5.3.1 spatial shader nodes on the paired CUDA renderer."""

import math

import numpy as np
import pytest

from test_hsr_arithmetic import _check
from test_hsr_material_fields import _hit
from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


@pytest.mark.parametrize('output', ['Fac', 'Color'])
def test_checker_generated_and_varying_scale(hsr_cuda_scene, tmp_path, output, unavailable_brick):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexChecker')
    node.inputs['Color1'].default_value = (.25, .5, .75, 1.)
    node.inputs['Color2'].default_value = (.8, .3, .1, 1.)
    if output == 'Fac':
        # An unreachable, unsupported color input must not affect the factor.
        brick = tree.nodes.new('ShaderNodeTexBrick')
        tree.links.new(brick.outputs['Color'], node.inputs['Color1'])
    xyz = tree.nodes.new('ShaderNodeSeparateXYZ')
    coord = tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(coord.outputs['Generated'], xyz.inputs['Vector'])
    scale = tree.nodes.new('ShaderNodeMath')
    scale.operation = 'MULTIPLY'
    tree.links.new(xyz.outputs['X'], scale.inputs[0])
    scale.inputs[1].default_value = 4.
    tree.links.new(scale.outputs[0], node.inputs['Scale'])
    socket = next(s for s in node.outputs if s.identifier == output)
    tree.links.new(socket, shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    field = mi.load_dict(converter.export_ctx.data_get('mat-Surface')['base_color'])
    loaded = converter.dict_to_scene()
    # Generated (.625,.7,1) * 2.5 gives cells (1,1,2).
    # Generated (.775,.7,1) * 3.1 gives cells (2,2,3).
    for x, factor, rgb in [(.25, 0., (.8, .3, .1)), (.55, 1., (.25, .5, .75))]:
        actual = np.asarray(field.eval_3(_hit(loaded, x), True)).reshape(3)
        np.testing.assert_allclose(actual, factor if output == 'Fac' else rgb, atol=2e-6)


@pytest.mark.parametrize('point,expected', [
    ((0., 0., 0.), 0.), ((0., .1, 1.5), 1.), ((-.1, -.1, -.1), 1.),
    ((-1., 1., 0.), 1.), ((2., 0., 0.), 1.), ((-2., 0., .01), 0.),
])
def test_checker_cell_boundaries(hsr_cuda_scene, tmp_path, point, expected):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexChecker')
    node.inputs['Scale'].default_value = 1.
    xyz = tree.nodes.new('ShaderNodeCombineXYZ')
    for socket, value in zip(xyz.inputs, point):
        socket.default_value = value
    tree.links.new(xyz.outputs[0], node.inputs['Vector'])
    _check(exporter, tmp_path, tree, shader, node.outputs[1], expected)


@pytest.mark.parametrize('mode,axis', [
    ('AXIS_ANGLE', (.25, -.5, .75)), ('AXIS_ANGLE', (0., 0., 0.)),
    ('X_AXIS', (1., 0., 0.)), ('Y_AXIS', (0., 1., 0.)), ('Z_AXIS', (0., 0., 1.)),
    ('EULER_XYZ', None),
])
@pytest.mark.parametrize('invert', [True, False])
def test_vector_rotate(hsr_cuda_scene, tmp_path, mode, axis, invert):
    from mathutils import Euler, Matrix, Vector

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeVectorRotate')
    node.rotation_type = mode
    node.invert = invert
    v = Vector((.8, .4, .2))
    c = Vector((.6, -.25, .3))
    node.inputs['Vector'].default_value = v
    node.inputs['Center'].default_value = c
    if axis is None:
        node.inputs['Rotation'].default_value = (.2, -.6, .4)
        r = Euler((.2, -.6, .4), 'XYZ').to_matrix()
    else:
        if mode == 'AXIS_ANGLE':
            node.inputs['Axis'].default_value = axis
        node.inputs['Angle'].default_value = .75
        r = Matrix.Rotation(.75, 3, Vector(axis)) if any(axis) else Matrix.Identity(3)
    if invert:
        r.transpose()
    _check(exporter, tmp_path, tree, shader, node.outputs[0], tuple(c + r @ (v - c)))


@pytest.mark.parametrize('output,expected', [('Normal', (.6, -.8, 0.)), ('Dot', -.8)])
def test_normal_direction_and_dot(hsr_cuda_scene, tmp_path, output, expected):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeNormal')
    node.outputs['Normal'].default_value = (.3, -.4, 0.)
    xyz = tree.nodes.new('ShaderNodeCombineXYZ')
    xyz.inputs['Y'].default_value = 2.
    tree.links.new(xyz.outputs[0], node.inputs['Normal'])
    _check(exporter, tmp_path, tree, shader, node.outputs[output], expected)


@pytest.mark.parametrize('custom_normal', [False, True])
def test_fresnel(hsr_cuda_scene, tmp_path, custom_normal):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeFresnel')
    node.inputs['IOR'].default_value = 1.5
    if custom_normal:
        normal = tree.nodes.new('ShaderNodeNormal')
        normal.outputs['Normal'].default_value = (0., .8, .6)
        tree.links.new(normal.outputs['Normal'], node.inputs['Normal'])
    tree.links.new(node.outputs[0], shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    field = mi.load_dict(converter.export_ctx.data_get('mat-Surface')['base_color'])
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    for cosine in (1., .5, -.5, -1.):
        # Rotate only in Blender's x,z plane. The custom y component then
        # contributes nothing to the dot product.
        si.wi = si.to_local(mi.Vector3f(math.sqrt(1. - cosine**2), 0., cosine))
        mu = abs(cosine) * (.6 if custom_normal else 1.)
        expected = mi.fresnel(mi.Float(mu), 1.5 if cosine > 0. else 1. / 1.5)[0][0]
        assert field.eval_1(si, True)[0] == pytest.approx(expected, abs=2e-6)
