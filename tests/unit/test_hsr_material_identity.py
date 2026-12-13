"""Check references on actual Blender library links and packed geometry."""

import bpy
import pytest

from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface


def _check_parts(converter):
    shapes = _nodes(converter, 'displace')
    assert len(shapes) == 2 and len({s['bsdf']['id'] for s in shapes}) == 2
    actual = sorted((s['height'], converter.export_ctx.data_get(s['bsdf']['id'])['roughness'])
                    for s in shapes)
    assert actual == [(.25, .125), (.75, .5)]
    with converter.bound_scene() as loaded:
        assert loaded.shapes()


@pytest.mark.parametrize('library', [True, False])
def test_material_names_survive_both_caches(hsr_cuda_scene, tmp_path, library):
    exporter, scene = hsr_cuda_scene
    local, shader = _surface(scene)
    tree = local.node_tree
    local.displacement_method = 'DISPLACEMENT'
    node = tree.nodes.new('ShaderNodeDisplacement')
    node.inputs['Scale'].default_value = .01
    node.inputs['Height'].default_value = .25
    tree.links.new(node.outputs[0], tree.get_output_node('CYCLES').inputs['Displacement'])
    shader.inputs['Roughness'].default_value = .125
    if library:
        path = str(tmp_path / 'materials.blend')
        bpy.data.libraries.write(path, {local})
        with bpy.data.libraries.load(path, link=True) as (_, output):
            output.materials = [local.name]
        other, = output.materials
        assert other.library is not None and other.name == local.name
    else:
        other = local.copy()
        local.name, other.name = 'Coat.1', 'Coat_1'
    shader.inputs['Roughness'].default_value = .5
    node.inputs['Height'].default_value = .75
    cube = bpy.data.objects['Cube']
    cube.data.materials.append(other)
    for i, face in enumerate(cube.data.polygons):
        face.material_index = i % 2
    converter = _export(exporter, tmp_path)
    _check_parts(converter)
    for i, face in enumerate(cube.data.polygons):
        face.material_index = 1 - i % 2
    _check_parts(_export(exporter, tmp_path / 'reversed', converter=converter))
