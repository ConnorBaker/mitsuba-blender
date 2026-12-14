"""Exercise native POLY packing in Blender without a render or device query."""

import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import bpy

sys.path[:0] = [os.environ['HSR_ADDON_CHECKOUT'], os.environ['MI_SITE_PACKAGES']]
import mitsuba as mi
import numpy as np

mi.set_variant('scalar_rgb')
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.io.exporter.export_context import ExportLoss


def matte():
    material = bpy.data.materials.new('Untextured opaque diffuse')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value = (0.24, 0.42, 0.17, 1.)
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(diffuse.outputs['BSDF'], output.inputs['Surface'])
    return material


def topology(scene, coordinates, offsets, case):
    data = bpy.data.hair_curves.new('Native POLY')
    obj = bpy.data.objects.new('Native POLY', data)
    scene.collection.objects.link(obj)
    tree = bpy.data.node_groups.new('Native POLY topology', 'GeometryNodeTree')
    tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    curve = tree.nodes.new('GeometryNodeConstructCurves')
    tree.links.new(value_list(tree, 'VECTOR', coordinates), curve.inputs['Positions'])
    tree.links.new(value_list(tree, 'INT', offsets), curve.inputs['Curve Offsets'])
    geometry = curve.outputs['Curves']
    if case == 'mixed_topology':
        node = tree.nodes.new('GeometryNodeCurveSplineType')
        node.spline_type = 'CATMULL_ROM'
        select = tree.nodes.new('FunctionNodeCompare')
        select.data_type = 'INT'
        select.operation = 'EQUAL'
        inputs = [pin for pin in select.inputs if pin.enabled and pin.bl_idname == 'NodeSocketInt']
        tree.links.new(tree.nodes.new('GeometryNodeInputIndex').outputs['Index'], inputs[0])
        inputs[1].default_value = 1
        tree.links.new(select.outputs['Result'], node.inputs['Selection'])
        tree.links.new(geometry, node.inputs['Curve'])
        geometry = node.outputs['Curve']
    if case == 'cyclic':
        node = tree.nodes.new('GeometryNodeSetSplineCyclic')
        node.inputs['Cyclic'].default_value = True
        tree.links.new(geometry, node.inputs['Geometry'])
        geometry = node.outputs['Geometry']
    out = tree.nodes.new('NodeGroupOutput')
    tree.links.new(geometry, out.inputs['Geometry'])
    mod = obj.modifiers.new('Native POLY topology', 'NODES')
    mod.node_group = tree
    bpy.context.view_layer.objects.active = obj
    assert bpy.ops.object.modifier_apply(modifier=mod.name) == {'FINISHED'}
    return obj


def authored(scene, case):
    coordinates = [[3, 0, 0], [3, 1, .25], [3, 2, .5], [3, 3, .75], [3, 4, 1]]
    if case == 'catmull_rom':
        data = bpy.data.hair_curves.new('Native Catmull-Rom')
        data.add_curves([2, 3])
        data.attributes['position'].data.foreach_set('vector', np.array(coordinates, 'f4').ravel())
        obj = bpy.data.objects.new('Native Catmull-Rom', data)
        scene.collection.objects.link(obj)
    else:
        obj = topology(scene, coordinates, [0, 2, 5], case)
        data = obj.data
    assert len(data.points) == 5 and len(data.curves) == 2
    if case != 'default_radius':
        radius = data.attributes.new('radius', 'FLOAT', 'POINT')
        r0 = {'taper': .03, 'zero': 0.}.get(case, .05)
        radius.data.foreach_set('value', [r0, .05, .1, .1, .1])
    if case != 'unset_material':
        data.materials.append(matte())
    if case in {'scale', 'nonuniform'}:
        obj.scale = (2., 2., 3. if case == 'nonuniform' else 2.)
        obj.location = (2., 0., 0.)
    if case == 'ray_mask':
        obj.visible_camera = False
    return obj


def value_list(tree, data_type, values):
    node = tree.nodes.new('GeometryNodeCombineList')
    node.data_type = data_type
    for _ in values[1:]:
        node.combine_list_items.new()
    for socket, value in zip(node.inputs, values):
        socket.default_value = value
    return node.outputs['List']


def constructed(scene):
    data = bpy.data.hair_curves.new('Constructed POLY')
    obj = bpy.data.objects.new('Constructed POLY', data)
    scene.collection.objects.link(obj)
    tree = bpy.data.node_groups.new('Construct and shade curves', 'GeometryNodeTree')
    tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    curve = tree.nodes.new('GeometryNodeConstructCurves')
    tree.links.new(value_list(tree, 'VECTOR', [(3., 0., 0.), (3., 1., 0.), (4., 2., .5)]),
                   curve.inputs['Positions'])
    tree.links.new(value_list(tree, 'INT', [0, 3]), curve.inputs['Curve Offsets'])
    material_node = tree.nodes.new('GeometryNodeSetMaterial')
    material_node.inputs['Material'].default_value = matte()
    tree.links.new(curve.outputs['Curves'], material_node.inputs['Geometry'])
    out = tree.nodes.new('NodeGroupOutput')
    tree.links.new(material_node.outputs['Geometry'], out.inputs['Geometry'])
    obj.modifiers.new('Construct Curve Modifier', 'NODES').node_group = tree


def scene_check(graph, name, expectation):
    with TemporaryDirectory() as directory:
        converter = SceneConverter(render=True, fail_on_scene_loss=True, use_native_poly_curves=True)
        converter.set_path(str(Path(directory) / 'scene.xml'))
        try:
            converter.scene_to_dict(graph)
        except ExportLoss as error:
            assert expectation is not None and error.key == 'native_curves_omitted', error
            assert expectation in str(error), error
            assert not (Path(directory) / 'curves.packed').exists()
            print('NATIVE_POLY_HOST', json.dumps({'graph': graph.mode, 'case': name,
                                                'loss': error.key, 'reason': expectation}), flush=True)
            return
        assert expectation is None, name
        entries = [row for row in converter.export_ctx.scene_data.values() if isinstance(row, dict)]
        shape, = [row for row in entries if row.get('type') == 'linearcurve']
        assert 'visibility' not in shape and 'to_world' not in shape
        assert not converter.export_ctx.accepted_losses
        packed = mi.PackedFile.open(str(Path(directory) / shape['filename']))
        entry = packed.entry(shape['index'])
        magic, ver, curves, n = struct.unpack('<4sIII', entry.read(16))
        assert magic == b'CURV' and ver == 1
        offsets = np.frombuffer(entry.read_array((curves + 1) * 4), dtype='<u4')
        points = np.frombuffer(entry.read_array(n * 16), dtype='<f4').reshape(n, 4)
        assert not entry.remaining()
        if name == 'construct':
            np.testing.assert_array_equal(offsets, [0, 3])
            np.testing.assert_array_equal(points[:, :3], [[3, 0, 0], [3, 1, 0], [4, 2, .5]])
            np.testing.assert_array_equal(points[:, 3], np.full(3, .005, 'f4'))
        else:
            expected = np.array([[3, 0, 0], [3, 1, .25], [3, 2, .5], [3, 3, .75], [3, 4, 1]],
                                dtype='f4')
            radius = np.full(5, .005, 'f4') if name == 'default_radius' else np.array(
                [.05, .05, .1, .1, .1], 'f4')
            if name == 'scale':
                expected = expected * 2 + [2, 0, 0]
                radius *= 2
            np.testing.assert_array_equal(offsets, [0, 2, 5])
            np.testing.assert_array_equal(points[:, :3], expected)
            np.testing.assert_array_equal(points[:, 3], radius)
        print('NATIVE_POLY_HOST', json.dumps({'graph': graph.mode, 'case': name,
                                            'offsets': offsets.tolist(), 'points': points.tolist()}), flush=True)


class NativePolyGraphOnly(bpy.types.RenderEngine):
    bl_idname = 'HSR_POLYCURVE_GRAPH_ONLY'
    bl_label = 'POLY curve scene export'

    def render(self, depsgraph):
        scene_check(depsgraph, 'construct', None)


cases = {
    'default_radius': None,
    'scale': None,
    'catmull_rom': 'all-POLY',
    'mixed_topology': 'all-POLY',
    'cyclic': 'Cyclic',
    'taper': 'Tapered',
    'zero': 'strictly positive',
    'unset_material': 'Diffuse',
    'nonuniform': 'uniform scale',
    'ray_mask': 'ray visibility',
}
for case, expectation in cases.items():
    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    authored(scene, case)
    bpy.context.view_layer.update()
    scene_check(bpy.context.evaluated_depsgraph_get(), case, expectation)

bpy.ops.wm.read_factory_settings(use_empty=False)
bpy.utils.register_class(NativePolyGraphOnly)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
constructed(scene)
bpy.context.view_layer.update()
scene_check(bpy.context.evaluated_depsgraph_get(), 'construct', 'render dependency graph')
scene.render.engine = NativePolyGraphOnly.bl_idname
bpy.ops.render.render()
bpy.utils.unregister_class(NativePolyGraphOnly)
