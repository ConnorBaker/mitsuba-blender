"""Export graph rules that can run without importing Blender."""
import importlib.util
from pathlib import Path

import pytest

source = Path(__file__).parents[1] / 'mitsuba_blender/io/exporter/spectral.py'
spec = importlib.util.spec_from_file_location('paired_spectral', source)
spectral = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spectral)
reconstruct = spectral.reconstruct_rgb_graphs


def test_shared_fields_are_reconstructed_once_per_color_boundary():
    image = {'type': 'bitmap', 'filename': 'test.png'}
    graph = {'type': 'math', 'in0': image, 'expr': 'in[0].r'}
    leaf = {'type': 'blender_principled', 'base_color': graph,
            'spec_tint': graph, 'normalmap': graph, 'roughness': graph}
    data = {'mat': {'type': 'twosided', 'bsdf': leaf}, 'shared': leaf,
            'light': {'type': 'area', 'radiance': graph}}
    converted = reconstruct(data)
    assert converted is not data
    assert converted['shared'] is converted['mat']['bsdf']
    for name in ('base_color', 'spec_tint'):
        field = converted['shared'][name]
        assert field['type'] == 'blender_rgb_reflectance'
        assert field['color'] is graph and leaf[name] is graph
    for name in ('normalmap', 'roughness'):
        assert converted['shared'][name] is graph
    light = converted['light']['radiance']
    assert light['type'] == 'blender_rgb_radiance'
    assert light['color'] is graph
    assert reconstruct(converted) is converted


@pytest.mark.parametrize('plugin', ['rgb', 'regular', 'irregular', 'd65', 'blackbody', 'ref'])
def test_native_sources_keep_their_interpretation(plugin):
    source = {'type': plugin}
    scene = {'light': {'type': 'area', 'radiance': source},
             'surface': {'type': 'blender_glass', 'color': source}}
    assert reconstruct(scene) is scene


def test_bitmap_reflectance_and_light_have_distinct_roles():
    image = {'type': 'bitmap', 'filename': 'test.png'}
    scene = {'light': {'type': 'blender_lamp', 'radiance': image},
             'surface': {'type': 'blender_glossy', 'color': image}}
    result = reconstruct(scene)
    assert result['surface'] is scene['surface']
    assert result['light']['radiance']['color'] is image


@pytest.mark.parametrize('shader,socket', [
    ('blender_thin_glass', 'color'), ('blender_thin_glass', 'spec_tint'),
    ('blender_refraction', 'color'),
])
def test_transmission_socket_uses_reflectance(shader, socket):
    graph = {'type': 'math', 'expr': 'rgb(0.5, 0.6, 0.4)'}
    data = {'type': shader, socket: graph, 'ior': graph}
    result = reconstruct(data)
    assert result[socket] == {'type': 'blender_rgb_reflectance', 'color': graph}
    assert result['ior'] is graph
    assert data[socket] is graph


def test_emission_reconstructs_before_layer_attenuation():
    graph = {'type': 'math', 'expr': 'rgb(.4, .6, .8)'}
    field = {'type': 'blender_layered_emission', 'radiance': graph,
             'clearcoat_tint': graph, 'sheen_tint': graph, 'mesh_normal': graph}
    scene = {'type': 'area', 'radiance': field}
    converted = reconstruct(scene)
    result = converted['radiance']
    assert result['type'] == field['type']
    assert result['radiance'] == {'type': 'blender_rgb_radiance', 'color': graph}
    for key in ('clearcoat_tint', 'sheen_tint'):
        assert result[key] == {'type': 'blender_rgb_reflectance', 'color': graph}
    assert result['mesh_normal'] is graph
    assert reconstruct(converted) is converted
    assert scene['radiance']['radiance'] is graph
