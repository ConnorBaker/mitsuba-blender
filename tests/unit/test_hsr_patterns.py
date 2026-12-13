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
