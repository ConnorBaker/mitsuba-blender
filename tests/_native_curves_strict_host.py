"""Check Blender 5.3 native Curves conversion in both dependency graphs.

The test render engine only exposes the render dependency graph.
It never allocates a film or runs an image renderer.
"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy

sys.path[:0] = [os.environ['HSR_ADDON_CHECKOUT'], os.environ['MI_SITE_PACKAGES']]
import mitsuba as mi

mi.set_variant('scalar_rgb')
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.io.exporter.export_context import ExportLoss

KEY = 'native_curves_omitted'
FLAGS = ('visible_camera', 'visible_diffuse', 'visible_glossy', 'visible_transmission',
         'visible_shadow', 'visible_volume_scatter', 'visible_raycast')


def native(collection, sizes=(2, 3)):
    data = bpy.data.hair_curves.new('Canopy filaments')
    if sizes:
        data.add_curves(sizes)
        for i, attr in enumerate(data.attributes['position'].data):
            attr.vector = (3., float(i), float(i) / 4.)
    obj = bpy.data.objects.new('Canopy filaments', data)
    collection.objects.link(obj)
    return obj


def value_list(tree, data_type, values):
    node = tree.nodes.new('GeometryNodeCombineList')
    node.data_type = data_type
    for _ in values[1:]:
        node.combine_list_items.new()
    for socket, value in zip(node.inputs, values):
        socket.default_value = value
    return node.outputs['List']


def construct(scene, *, convert_to_mesh=False):
    if convert_to_mesh:
        source = bpy.data.meshes.new('Receiver')
        owner = bpy.data.objects.new('Constructed curves mesh', source)
        scene.collection.objects.link(owner)
    else:
        owner = native(scene.collection, ())
    tree = bpy.data.node_groups.new('Construct Curves fixture', 'GeometryNodeTree')
    tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    out = tree.nodes.new('NodeGroupOutput')
    curve = tree.nodes.new('GeometryNodeConstructCurves')
    points = value_list(tree, 'VECTOR', [(3., 0., 0.), (3., 1., 0.), (3.5, 2., .5)])
    offsets = value_list(tree, 'INT', [0, 3])
    tree.links.new(points, curve.inputs['Positions'])
    tree.links.new(offsets, curve.inputs['Curve Offsets'])
    effective = curve.outputs['Curves']
    if convert_to_mesh:
        profile = tree.nodes.new('GeometryNodeCurvePrimitiveCircle')
        profile.inputs['Radius'].default_value = .02
        sweep = tree.nodes.new('GeometryNodeCurveToMesh')
        tree.links.new(effective, sweep.inputs['Curve'])
        tree.links.new(profile.outputs['Curve'], sweep.inputs['Profile Curve'])
        effective = sweep.outputs['Mesh']
    tree.links.new(effective, out.inputs['Geometry'])
    owner.modifiers.new('Curve topology', 'NODES').node_group = tree
    return owner


def viewport_switch(scene, *, dormant=False, nested=False):
    obj = construct(scene)
    group = obj.modifiers[0].node_group
    predicate = group.nodes.new('GeometryNodeIsViewport')
    out = next(node for node in group.nodes if node.bl_idname == 'NodeGroupOutput')
    prior = out.inputs['Geometry'].links[0].from_socket
    switch = group.nodes.new('GeometryNodeSwitch')
    switch.input_type = 'GEOMETRY'
    group.links.new(predicate.outputs['Is Viewport'], switch.inputs['Switch'])
    group.links.new(prior, switch.inputs['False'])
    if dormant:
        group.links.remove(out.inputs['Geometry'].links[0])
    else:
        group.links.new(switch.outputs['Output'], out.inputs['Geometry'])
    if nested:
        outer = bpy.data.node_groups.new('Outer fixture', 'GeometryNodeTree')
        outer.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        out = outer.nodes.new('NodeGroupOutput')
        sub = outer.nodes.new('GeometryNodeGroup')
        sub.node_tree = group
        outer.links.new(sub.outputs['Geometry'], out.inputs['Geometry'])
        obj.modifiers[0].node_group = outer


def modifier_visible_in(scene, *, render):
    modifier = construct(scene).modifiers[0]
    modifier.show_render = render
    modifier.show_viewport = not render


def collection_instance(scene, *, hidden=False):
    prototype = bpy.data.collections.new('Unlinked curve prototype')
    native(prototype)
    placement = bpy.data.objects.new('Curve placement', None)
    scene.collection.objects.link(placement)
    placement.instance_type = 'COLLECTION'
    placement.instance_collection = prototype
    placement.hide_render = hidden


def indirect(scene):
    collection = bpy.data.collections.new('Indirect strand layer')
    scene.collection.children.link(collection)
    bpy.context.view_layer.layer_collection.children[collection.name].indirect_only = True
    visibility(native(collection), 'visible_camera')


def visibility(obj, flag):
    for prop in FLAGS:
        setattr(obj, prop, prop == flag)


def layer_off(scene):
    native(scene.collection)
    bpy.context.view_layer.use_strand = False


def cases():
    yield 'native', lambda s: native(s.collection), KEY
    yield 'construct_curves', construct, KEY
    yield 'render_only_modifier', lambda s: modifier_visible_in(s, render=True), KEY
    yield 'viewport_only_modifier', lambda s: modifier_visible_in(s, render=False), None
    yield 'viewport_switch', viewport_switch, KEY
    yield 'nested_viewport_switch', lambda s: viewport_switch(s, nested=True), KEY
    yield 'dormant_viewport_switch', lambda s: viewport_switch(s, dormant=True), None
    yield 'construct_to_mesh', lambda s: construct(s, convert_to_mesh=True), None
    yield 'collection_instance', collection_instance, KEY
    yield 'hidden_placement', lambda s: collection_instance(s, hidden=True), None
    yield 'hidden', lambda s: setattr(native(s.collection), 'hide_render', True), None
    yield 'strands_disabled', layer_off, None
    yield 'empty', lambda s: native(s.collection, ()), None
    yield 'single_point', lambda s: native(s.collection, (1, 1)), None
    yield 'camera_only_indirect', indirect, None
    yield 'shadow_only', lambda s: visibility(native(s.collection), 'visible_shadow'), KEY
    yield 'raycast_only', lambda s: visibility(native(s.collection), 'visible_raycast'), KEY


def convert(graph, name, *, strict=True):
    with TemporaryDirectory() as path:
        exporter = SceneConverter(render=True, fail_on_scene_loss=strict)
        exporter.set_path(str(Path(path) / 'scene.xml'))
        shapes = []
        for instance in graph.object_instances:
            obj = instance.object
            if obj.type == 'CURVES':
                shapes.append([obj.name, instance.is_instance, len(obj.data.points), len(obj.data.curves)])
        try:
            exporter.scene_to_dict(graph)
        except ExportLoss as exc:
            loss = exc.key
        else:
            loss = None
        entries = list(exporter.export_ctx.scene_data.values())
        return {
            'graph': graph.mode,
            'fixture': name,
            'loss': loss,
            'native_shapes': shapes,
            'packed_shapes': sum(isinstance(x, dict) and x.get('type') == 'packed' for x in entries),
            'accepted': exporter.export_ctx.accepted_losses,
        }


checks = []
active = None


class CurveGraphOnly(bpy.types.RenderEngine):
    bl_idname = 'HSR_NATIVE_CURVE_GRAPH_ONLY'
    bl_label = 'Native curve graph inspection'

    def render(self, depsgraph):
        checks.append(convert(depsgraph, active))


expected = {}
for active, prepare, loss in cases():
    expected[active] = loss
    bpy.ops.wm.read_factory_settings(use_empty=False)
    bpy.utils.register_class(CurveGraphOnly)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    prepare(scene)
    bpy.context.view_layer.update()
    checks.append(convert(bpy.context.evaluated_depsgraph_get(), active))
    scene.render.engine = CurveGraphOnly.bl_idname
    bpy.ops.render.render()
    bpy.utils.unregister_class(CurveGraphOnly)

assert len(checks) == 2 * len(expected), len(checks)
candidate = os.environ.get('HSR_CURVES_CANDIDATE') == '1'
detects_switch = os.environ.get('HSR_CURVES_VIEWPORT_SWITCH') == '1'
for row in checks:
    name = row['fixture']
    print('NATIVE_CURVES_HOST', json.dumps(row), flush=True)
    if expected[name]:
        assert row['native_shapes'], row
    if name == 'construct_curves':
        assert row['native_shapes'] == [['Canopy filaments', False, 3, 1]], row
    if name in {'render_only_modifier', 'viewport_only_modifier', 'viewport_switch', 'nested_viewport_switch'}:
        generated = (name != 'viewport_only_modifier') == (row['graph'] == 'RENDER')
        count, curves = (3, 1) if generated else (0, 0)
        assert row['native_shapes'] == [['Canopy filaments', False, count, curves]], row
    wanted = expected[name] if candidate else None
    if not detects_switch and name in {'viewport_switch', 'nested_viewport_switch'} and row['graph'] == 'VIEWPORT':
        wanted = None
    assert row['loss'] == wanted, row
    if name == 'construct_to_mesh':
        assert row['packed_shapes'] == 2 and not row['native_shapes'], row

if candidate:
    bpy.ops.wm.read_factory_settings(use_empty=False)
    bpy.context.scene.render.engine = 'CYCLES'
    native(bpy.context.scene.collection)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    relaxed = convert(graph, 'relaxed', strict=False)
    assert relaxed['loss'] is None and relaxed['packed_shapes'] == 1 and not relaxed['accepted'], relaxed
    os.environ['MITSUBA_BLENDER_ALLOW_LOSS'] = KEY
    try:
        allowed = convert(graph, 'allowed')
        assert allowed['loss'] is None and allowed['packed_shapes'] == 1 and allowed['accepted'] == {KEY: 1}, allowed
    finally:
        os.environ.pop('MITSUBA_BLENDER_ALLOW_LOSS')
    for row in (relaxed, allowed):
        print('NATIVE_CURVES_HOST', json.dumps(row), flush=True)
