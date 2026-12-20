"""Check image sharing after conversion without constructing a scene."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import numpy as np


def test_shared_image_is_exact_and_local(mi_addon, jit_variant):
    share_image_lookups = import_module(f'{mi_addon}.io.exporter.image_resources').share_image_lookups
    image = dict(type='blender_image', filename='tex.png', output='Color',
                 extension='CLIP', interpolation='Cubic', raw=False)
    sample = dict(image, to_uv=SimpleNamespace(matrix=np.eye(4, dtype=np.float32)))
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 3] = 1.e-7
    other = dict(sample, to_uv=SimpleNamespace(matrix=matrix))
    graph = {'type': 'scene', 'a': {'type': 'rgb_curve', 'color': sample},
             'b': {'type': 'math', 'in0': deepcopy(sample), 'in1': sample},
             'c': {'type': 'math', 'in0': other},
             'd': {'type': 'math', 'in0': dict(sample, raw=True),
                   'in1': dict(sample, output='Alpha'), 'in2': dict(sample, associate_srgb=True),
                   'in3': dict(sample, extension='REPEAT'), 'in4': dict(sample, interpolation='Linear')}}
    out = share_image_lookups(graph)
    key = out['a']['color']['id']
    assert out['b']['in0'] == out['b']['in1'] == {'type': 'ref', 'id': key}
    assert all('id' not in el for name in ('c', 'd') for el in out[name].values() if isinstance(el, dict))
    assert 'id' not in sample and 'id' not in graph['b']['in0']
    assert share_image_lookups(graph)['a']['color']['id'] == key


def test_editable_and_addressed_fields_stay_distinct(mi_addon, jit_variant):
    share_image_lookups = import_module(f'{mi_addon}.io.exporter.image_resources').share_image_lookups
    bitmap = dict(type='bitmap', filename='tex.png')
    image = dict(bitmap, type='blender_image')
    graph = {'type': 'scene', 'image-sample-0': {'type': 'diffuse'},
             'm': {'type': 'math', 'a': bitmap, 'b': bitmap,
                   'c': dict(image, id='image-sample-1'),
                   'd': image, 'e': image, 'f': image, 'g': {'type': 'ref', 'id': 'm.e'}}}
    out = share_image_lookups(graph)['m']
    assert out['a'] == out['b'] == bitmap
    assert out['c']['id'] == 'image-sample-1' and out['e'] == image
    assert out['d']['id'] == 'image-sample-2'
    assert out['f'] == {'type': 'ref', 'id': 'image-sample-2'}
    assert out['g'] == graph['m']['g']


def test_equal_image_inputs_do_not_merge_materials(mi_addon, jit_variant):
    share_image_lookups = import_module(f'{mi_addon}.io.exporter.image_resources').share_image_lookups
    image = dict(type='blender_image', filename='tex.png')
    data = {'type': 'scene',
            'a': {'type': 'diffuse', 'reflectance': image},
            'b': {'type': 'diffuse', 'reflectance': image},
            'math': {'type': 'math', 'in0': image, 'in1': image}}
    out = share_image_lookups(data)
    assert out['a'] == data['a'] and out['b'] == data['b']
    assert out['math']['in1'] == {'type': 'ref', 'id': out['math']['in0']['id']}
