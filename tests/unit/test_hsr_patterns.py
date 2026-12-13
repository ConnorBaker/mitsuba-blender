"""Evaluate Cycles procedural shaders on the exported default cube."""

import math

import numpy as np
import pytest

from test_hsr_material_fields import _hit
from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _evaluate(exporter, tmp_path, node, shader, identifier):
    import mitsuba as mi

    output = next(s for s in node.outputs if s.identifier == identifier)
    node.id_data.links.new(output, shader.inputs['Base Color'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')['base_color']
    assert params['channel'] == identifier.lower()
    field = mi.load_dict(params)
    loaded = converter.dict_to_scene()
    # The hit (.25, .4, 1.) has generated coordinates (.625, .7, 1.).
    return np.asarray(field.eval_3(_hit(loaded), True)).reshape(3), params


@pytest.mark.parametrize('output', ['Color', 'Fac'])
def test_distorted_ring(hsr_cuda_scene, tmp_path, output):
    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    tree = material.node_tree
    wave = tree.nodes.new('ShaderNodeTexWave')
    wave.wave_type, wave.wave_profile, wave.rings_direction = 'RINGS', 'TRI', 'SPHERICAL'
    wave.inputs['Scale'].default_value = 1.75
    wave.inputs['Detail'].default_value = 2.25
    wave.inputs['Detail Scale'].default_value = .875
    wave.inputs['Detail Roughness'].default_value = .375
    wave.inputs['Phase Offset'].default_value = -.8125
    coord = tree.nodes.new('ShaderNodeTexCoord')
    split = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(coord.outputs['Generated'], split.inputs[0])
    add = tree.nodes.new('ShaderNodeMath')
    add.operation = 'ADD'
    tree.links.new(split.outputs[0], add.inputs[0])
    add.inputs[1].default_value = .5
    tree.links.new(add.outputs[0], wave.inputs['Distortion'])
    value, params = _evaluate(exporter, tmp_path, wave, shader, output)
    assert params['distortion']['type'] == 'math'
    np.testing.assert_allclose(value, .894891739, atol=2.e-5)


@pytest.mark.parametrize('output', ['Color', 'Fac'])
def test_magic_depth(hsr_cuda_scene, tmp_path, output):
    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    magic = material.node_tree.nodes.new('ShaderNodeTexMagic')
    magic.turbulence_depth = 10
    magic.inputs['Scale'].default_value = 1.25
    magic.inputs['Distortion'].default_value = .875
    value, params = _evaluate(exporter, tmp_path, magic, shader, output)
    assert params['turbulence_depth'] == 10
    color = np.array([.998932064, .313022912, .589369118])
    np.testing.assert_allclose(value, color.mean() if output == 'Fac' else color, atol=2.e-5)


@pytest.mark.parametrize('output', ['Color', 'Fac'])
def test_brick(hsr_cuda_scene, tmp_path, output):
    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    tree = material.node_tree
    brick = tree.nodes.new('ShaderNodeTexBrick')
    brick.offset, brick.offset_frequency = .375, 2
    brick.squash, brick.squash_frequency = 1.25, 3
    for name, value in [('Scale', 1.), ('Mortar Size', .03125), ('Mortar Smooth', .625),
                        ('Brick Width', .5), ('Row Height', .25), ('Bias', -.1875)]:
        brick.inputs[name].default_value = value
    color = tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(color.outputs['Generated'], brick.inputs['Color1'])
    brick.inputs['Color2'].default_value = (1., .1, .4, 1.)
    value, params = _evaluate(exporter, tmp_path, brick, shader, output)
    if output == 'Color':
        expected = np.array([.625, .7, 1.]) * (1. - .456330478) + np.array([1., .1, .4]) * .456330478
    else:
        assert not {'color1', 'color2', 'mortar', 'bias'}.intersection(params)
        expected = 0.
    np.testing.assert_allclose(value, expected, atol=2.e-6)


@pytest.mark.parametrize('mode, x', [('POINT', 1.15), ('TEXTURE', .475), ('VECTOR', 1.4)])
def test_texture_storage_transform(hsr_cuda_scene, tmp_path, mode, x):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    wave = mat.node_tree.nodes.new('ShaderNodeTexWave')
    wave.wave_type, wave.wave_profile, wave.bands_direction = 'BANDS', 'SIN', 'X'
    wave.inputs['Scale'].default_value = .25
    mapping = wave.texture_mapping
    mapping.vector_type = mode
    mapping.mapping_x, mapping.mapping_y, mapping.mapping_z = 'Y', 'NONE', 'X'
    mapping.scale = (2., 1., 1.)
    mapping.translation = (-.25, 0., 0.)
    value, params = _evaluate(exporter, tmp_path, wave, shader, 'Color')
    assert params['vector']['type'] == 'mapping'
    expected = .5 - .5 * math.cos((x * .25 + 1.e-6) * .999999 * 20.)
    np.testing.assert_allclose(value, expected, atol=2.e-6)


@pytest.mark.parametrize('dimension,feature,output,metric', [
    (1, 'F1', 'W', 'EUCLIDEAN'),
    (2, 'F2', 'Distance', 'CHEBYCHEV'),
    (2, 'SMOOTH_F1', 'Color', 'MINKOWSKI'),
    (3, 'DISTANCE_TO_EDGE', 'Distance', 'EUCLIDEAN'),
    (3, 'N_SPHERE_RADIUS', 'Radius', 'EUCLIDEAN'),
    (4, 'F1', 'Position', 'MANHATTAN'),
    (4, 'SMOOTH_F1', 'W', 'EUCLIDEAN'),
])
def test_voronoi(hsr_cuda_scene, tmp_path, dimension, feature, output, metric):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexVoronoi')
    node.voronoi_dimensions = f'{dimension}D'
    node.feature = feature
    node.distance = metric
    node.normalize = True
    node.inputs['Scale'].default_value = 1.75
    if feature != 'N_SPHERE_RADIUS':
        node.inputs['Detail'].default_value = 1.5
    if dimension in (1, 4):
        node.inputs['W'].default_value = .125
    if metric == 'MINKOWSKI':
        node.inputs['Exponent'].default_value = 1.5
    values, params = _evaluate(exporter, tmp_path, node, shader, output)
    assert mi.variant() == 'cuda_ad_rgb'
    assert params['type'] == 'blender_voronoi' and params['feature'] == feature
    assert params['dimensions'] == dimension and params['scale'] == 1.75
    assert ('w' in params) == (dimension in (1, 4))
    assert ('vector' in params) == (dimension > 1)
    assert ('detail' in params) == (feature != 'N_SPHERE_RADIUS')
    assert ('exponent' in params) == (metric == 'MINKOWSKI')
    assert np.all(np.isfinite(values))
    if output in ('Distance', 'Radius'):
        assert values[0] >= 0.
    if output == 'Radius':
        assert values[0] > 0.


def test_voronoi_collapsed_octave(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    node = mat.node_tree.nodes.new('ShaderNodeTexVoronoi')
    node.feature = 'DISTANCE_TO_EDGE'
    node.inputs['Detail'].default_value = 1.5
    node.inputs['Lacunarity'].default_value = 0.
    with pytest.raises(exporter.export_context.ExportLoss, match='nonzero lacunarity'):
        _evaluate(exporter, tmp_path, node, shader, 'Distance')
    node.inputs['Detail'].default_value = 0.
    field, _ = _evaluate(exporter, tmp_path, node, shader, 'Distance')
    assert np.all(np.isfinite(field))


@pytest.mark.parametrize('output', ['Value', 'Phase', 'Intensity'])
@pytest.mark.parametrize('dimension', ['2D', '3D'])
def test_gabor(hsr_cuda_scene, tmp_path, dimension, output):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexGabor')
    node.gabor_type = dimension
    node.inputs['Scale'].default_value = 1.75
    node.inputs['Anisotropy'].default_value = .375
    angle = next(s for s in node.inputs if s.identifier == f'Orientation {dimension}')
    angle.default_value = -.5 if dimension == '2D' else (-.25, .5, .125)
    uvw = tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(uvw.outputs['Generated'], node.inputs['Frequency'])
    values, params = _evaluate(exporter, tmp_path, node, shader, output)
    assert mi.variant() == 'cuda_ad_rgb'
    assert params['type'] == 'blender_gabor' and params['dimensions'] == int(dimension[0])
    assert params['anisotropy'] == .375 and params['scale'] == 1.75
    assert isinstance(params['frequency'], dict)
    if dimension == '2D':
        assert params['orientation'] == -.5
    else:
        np.testing.assert_allclose(params['orientation']['value'], [-.25, .5, .125])
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, values[0])
