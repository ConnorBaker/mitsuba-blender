"""Run in factory-startup Blender with the Nix Mitsuba Python profile.

This exercises the exporter and dependency graphs without invoking an image renderer.
"""

from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory

import bpy

sys.path.insert(0, os.environ['MI_SITE_PACKAGES'])
sys.path.insert(0, os.environ.get('HSR_POINTCLOUD_EXPORT_SOURCE',
                                 str(Path(__file__).resolve().parents[1])))
import mitsuba as mi

mi.set_variant('scalar_rgb')
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.io.exporter.export_context import ExportLoss

FLAGS = ('visible_camera', 'visible_diffuse', 'visible_glossy',
         'visible_transmission', 'visible_shadow', 'visible_volume_scatter', 'visible_raycast')


def pointcloud(collection, kind='POINTS', count=2):
    data = bpy.data.pointclouds.new('Cloud')
    data.resize(count)
    data.type = kind
    for index, point in enumerate(data.points):
        point.co = (4., 0., float(index))
        point.radius = 0.25
    cloud = bpy.data.objects.new('Cloud', data)
    collection.objects.link(cloud)
    return cloud


def collection_instance(scene, hide=None):
    collection = bpy.data.collections.new('Prototype')
    cloud = pointcloud(collection)
    if hide == 'source_parent':
        source_parent = bpy.data.objects.new('Hidden authored parent', None)
        source_parent.hide_render = True
        collection.objects.link(source_parent)
        cloud.parent = source_parent
    placement = bpy.data.objects.new('Cloud placement', None)
    placement.instance_type = 'COLLECTION'
    placement.instance_collection = collection
    scene.collection.objects.link(placement)
    if hide == 'object':
        placement.hide_render = True
    elif hide == 'collection':
        container = bpy.data.collections.new('Hidden placement')
        scene.collection.children.link(container)
        container.objects.link(placement)
        scene.collection.objects.unlink(placement)
        container.hide_render = True
    elif hide == 'rays':
        for flag in FLAGS:
            setattr(placement, flag, False)
    elif hide == 'prototype':
        collection.hide_render = True
    return cloud


def generated_cloud(scene, kind='POINTS'):
    cube = scene.objects['Cube']
    mod = cube.modifiers.new('Generate point cloud', 'NODES')
    tree = bpy.data.node_groups.new('Point generator', 'GeometryNodeTree')
    mod.node_group = tree
    tree.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    input_node = tree.nodes.new('NodeGroupInput')
    output_node = tree.nodes.new('NodeGroupOutput')
    points = tree.nodes.new('GeometryNodeMeshToPoints')
    tree.links.new(input_node.outputs['Geometry'], points.inputs['Mesh'])
    if kind == 'GAUSSIAN_SPLAT':
        type_node = tree.nodes.new('GeometryNodePointsSetType')
        type_node.inputs['Type'].default_value = '3D Gaussian Splat'
        tree.links.new(points.outputs['Points'], type_node.inputs['Points'])
        tree.links.new(type_node.outputs['Points'], output_node.inputs['Geometry'])
    else:
        tree.links.new(points.outputs['Points'], output_node.inputs['Geometry'])


def camera_only_indirect(scene, *, holdout=False, raycast=False):
    collection = bpy.data.collections.new('Indirect only')
    scene.collection.children.link(collection)
    cloud = pointcloud(collection)
    for flag in FLAGS:
        setattr(cloud, flag, flag == 'visible_camera' or (raycast and flag == 'visible_raycast'))
    layer_collection = bpy.context.view_layer.layer_collection.children[collection.name]
    layer_collection.indirect_only = True
    layer_collection.holdout = holdout
    return cloud


def check(graph, expectation, label):
    observed = []
    for instance in graph.object_instances:
        obj = instance.object
        if obj.type == 'POINTCLOUD':
            observed.append((obj.name, obj.data.type, instance.is_instance, instance.show_self,
                             obj.is_instancer, obj.show_instancer_for_render,
                             instance.parent.name if instance.is_instance and instance.parent else None))
    with TemporaryDirectory() as directory:
        converter = SceneConverter(render=True, fail_on_scene_loss=True)
        converter.set_path(str(Path(directory) / 'scene.xml'))
        try:
            converter.scene_to_dict(graph)
        except ExportLoss as error:
            assert error.key == 'pointcloud_omitted', str(error)
            actual = 'refused'
        else:
            actual = 'accepted'
        assert not converter.export_ctx.accepted_losses
    print('POINTCLOUD', graph.mode, label, actual, observed, flush=True)
    return expectation == actual


def hidden_collection(scene, *, also_visible=False):
    hidden = bpy.data.collections.new('Hidden route')
    scene.collection.children.link(hidden)
    hidden.hide_render = True
    cloud = pointcloud(hidden)
    if also_visible:
        scene.collection.objects.link(cloud)


def check_loss_override():
    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    pointcloud(scene.collection, 'GAUSSIAN_SPLAT')
    bpy.context.view_layer.update()
    for explicit in (False, True):
        if explicit:
            os.environ['MITSUBA_BLENDER_ALLOW_LOSS'] = 'pointcloud_omitted'
        try:
            with TemporaryDirectory() as directory:
                converter = SceneConverter(render=True, fail_on_scene_loss=explicit)
                converter.set_path(str(Path(directory) / 'scene.xml'))
                converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
                expected = {'pointcloud_omitted': 1} if explicit else {}
                assert converter.export_ctx.accepted_losses == expected
                assert any('[pointcloud_omitted]' in warning for warning in converter.export_ctx.warnings)
                assert any(value.get('type') == 'packed' for value in converter.export_ctx.scene_data.values()
                           if isinstance(value, dict))
        finally:
            os.environ.pop('MITSUBA_BLENDER_ALLOW_LOSS', None)


def cases():
    for kind in ('POINTS', 'GAUSSIAN_SPLAT'):
        yield f'direct_{kind}', lambda scene, kind=kind: pointcloud(scene.collection, kind), 'refused'
    yield 'empty', lambda scene: pointcloud(scene.collection, count=0), 'accepted'
    yield 'hidden', lambda scene: setattr(pointcloud(scene.collection), 'hide_render', True), 'accepted'
    yield 'hidden_collection', hidden_collection, 'accepted'
    yield 'visible_collection_route', lambda scene: hidden_collection(scene, also_visible=True), 'refused'
    yield 'instance', collection_instance, 'refused'
    for hidden in ('object', 'collection', 'rays', 'prototype'):
        yield f'instance_{hidden}', lambda scene, hidden=hidden: collection_instance(scene, hidden), 'accepted'
    yield 'instance_hidden_source_parent', lambda scene: collection_instance(scene, 'source_parent'), 'refused'
    yield 'generated', generated_cloud, 'refused'
    yield 'generated_GAUSSIAN_SPLAT', lambda scene: generated_cloud(scene, 'GAUSSIAN_SPLAT'), 'refused'
    yield 'indirect', camera_only_indirect, 'accepted'
    yield 'holdout', lambda scene: camera_only_indirect(scene, holdout=True), 'refused'
    yield 'raycast', lambda scene: camera_only_indirect(scene, raycast=True), 'refused'


problems = []
render_case = None


class HSRGraphOnly(bpy.types.RenderEngine):
    bl_idname = 'HSR_POINTCLOUD_GRAPH_ONLY'
    bl_label = 'Dependency graph inspection'

    def render(self, depsgraph):
        # Blender only supplies its render evaluation graph. This engine
        # creates no film, samples no rays, and invokes no renderer.
        label, expectation = render_case
        if not check(depsgraph, expectation, label):
            problems.append((depsgraph.mode, label))


for name, setup, expected in cases():
    bpy.ops.wm.read_factory_settings(use_empty=False)
    bpy.utils.register_class(HSRGraphOnly)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.film_transparent_glass = False
    setup(scene)
    bpy.context.view_layer.update()
    if not check(bpy.context.evaluated_depsgraph_get(), expected, name):
        problems.append(('VIEWPORT', name))
    scene.render.engine = HSRGraphOnly.bl_idname
    render_case = (name, expected)
    bpy.ops.render.render()
    bpy.utils.unregister_class(HSRGraphOnly)

assert not problems, problems
check_loss_override()
print("POINTCLOUD_GRAPH_CHECKS_PASSED", flush=True)
