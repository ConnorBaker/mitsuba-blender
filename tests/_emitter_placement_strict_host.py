"""Exercise Blender placement and emitter policy without producing any image."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy

sys.path[:0] = [os.environ["HSR_POINTCLOUD_EXPORT_SOURCE"], os.environ["MI_SITE_PACKAGES"]]
import mitsuba as mi

mi.set_variant("scalar_rgb")
from mitsuba_blender.io.exporter import SceneConverter, _render_visible_objects
from mitsuba_blender.io.exporter.export_context import ExportLoss


def generate_geometry(owner, *, points):
    tree = bpy.data.node_groups.new("Geometry to cloud", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    incoming = tree.nodes.new("NodeGroupInput")
    outgoing = tree.nodes.new("NodeGroupOutput")
    if points:
        node = tree.nodes.new("GeometryNodeMeshToPoints")
        input_name, output_name = "Mesh", "Points"
    else:
        node = tree.nodes.new("GeometryNodeGeometryToInstance")
        input_name, output_name = "Geometry", "Instances"
    tree.links.new(incoming.outputs["Geometry"], node.inputs[input_name])
    tree.links.new(node.outputs[output_name], outgoing.inputs["Geometry"])
    owner.modifiers.new("Generate evaluated geometry", "NODES").node_group = tree


def emissive_mesh(collection):
    mesh = bpy.data.meshes.new("Emissive patch geometry")
    mesh.from_pydata([(3, 0, 0), (4, 0, 0), (4, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("Emissive patch", mesh)
    collection.objects.link(obj)
    material = bpy.data.materials.new("Emissive patch material")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 2
    tree.links.new(emission.outputs[0], output.inputs["Surface"])
    obj.data.materials.append(material)
    return obj


def setup(scene, kind, mode):
    layer_owner = bpy.data.collections.new("Layer visibility")
    scene.collection.children.link(layer_owner)
    layer = bpy.context.view_layer.layer_collection.children[layer_owner.name]
    layer.indirect_only = mode in {"indirect", "allowed_indirect"}
    layer.holdout = mode == "holdout"
    if kind == "gn_pointcloud":
        target = scene.objects["Cube"]
        for collection in list(target.users_collection):
            collection.objects.unlink(target)
        layer_owner.objects.link(target)
        generate_geometry(target, points=True)
        target.visible_diffuse = target.visible_glossy = target.visible_transmission = False
        target.visible_shadow = target.visible_volume_scatter = target.visible_raycast = False
        return

    bpy.data.objects.remove(scene.objects["Cube"], do_unlink=True)
    if kind in {"direct_mesh", "gn_mesh"}:
        mesh = emissive_mesh(layer_owner)
        if kind == "gn_mesh":
            generate_geometry(mesh, points=False)
        if mode == "source_camera_hidden":
            mesh.visible_camera = False
        return
    prototype = bpy.data.collections.new("Emitter prototype")
    if kind == "instance_mesh":
        emissive_mesh(prototype)
    elif kind == "instance_light":
        light = bpy.data.lights.new("Rectangular source", "AREA")
        light.energy = 0. if mode == "zero_power" else 20.
        source = bpy.data.objects.new("Rectangular source", light)
        source.visible_camera = mode != "source_camera_hidden"
        prototype.objects.link(source)
    placement = bpy.data.objects.new("Emitter placement", None)
    placement.instance_type = "COLLECTION"
    placement.instance_collection = prototype
    layer_owner.objects.link(placement)
    if mode == "shared_with_visible":
        visible = placement.copy()
        visible.name = "Visible emitter placement"
        scene.collection.objects.link(visible)
    if mode in {"placement_camera_hidden", "shared_with_visible"}:
        placement.visible_camera = False


def graph_check(graph, case, mode):
    record = {"graph": graph.mode, "fixture": case, "mode": mode}
    with TemporaryDirectory() as directory:
        converter = SceneConverter(render=True, fail_on_scene_loss=True, use_cycles_surface=True)
        converter.set_path(str(Path(directory) / "scene.xml"))
        cloud_present = False
        converter.render_visible_objects = _render_visible_objects(graph.scene)
        for instance in graph.object_instances:
            obj = instance.object
            if (obj.name in {"Emissive patch", "Rectangular source"}
                    and (case != "gn_mesh" or instance.is_instance)):
                placement = instance.parent if instance.is_instance else obj
                original = placement.original
                layer = graph.view_layer
                holdout = placement.is_holdout or original.holdout_get(view_layer=layer)
                record.update(source_camera=obj.visible_camera,
                              placement_camera=placement.visible_camera,
                              holdout=holdout,
                              indirect_only=original.indirect_only_get(view_layer=layer))
                record["cycles_camera"] = (obj.visible_camera and placement.visible_camera
                                           and (holdout or not record["indirect_only"]))
            if obj.type == "POINTCLOUD":
                cloud_present = True
                assert case == "gn_pointcloud" and instance.is_instance
                placement = instance.parent.original
                assert placement.name == "Cube"
                record["camera_flag"] = instance.parent.visible_camera
                record["indirect_only"] = placement.indirect_only_get(view_layer=graph.view_layer)
                record["holdout"] = placement.holdout_get(view_layer=graph.view_layer)
                record["contributing_pointcloud"] = converter._visible_pointcloud(graph, instance, False)
        assert cloud_present == (case == "gn_pointcloud")
        try:
            converter.scene_to_dict(graph)
        except ExportLoss as e:
            record["strict_loss"] = e.key
        else:
            record["strict_loss"] = None
            record["allowed_losses"] = dict(converter.export_ctx.accepted_losses)
            entries = converter.export_ctx.scene_data.values()
            record["emitter_shapes_visibility"] = [
                value.get("visibility", "all") for value in entries
                if isinstance(value, dict) and value.get("emitter") and value.get("type") != "scene"
            ]
    print("EMITTER_VISIBILITY_RECEIPT", json.dumps(record), flush=True)
    return record


rows = []


class HSRVisibilityGraphOnly(bpy.types.RenderEngine):
    bl_idname = "HSR_VISIBILITY_GRAPH_ONLY"
    bl_label = "Visibility dependency graph inspection"

    def render(self, depsgraph):
        rows.append(graph_check(depsgraph, *active))


cases = {
    "gn_pointcloud": ("indirect", "holdout", "plain"),
    "direct_mesh": ("indirect", "holdout", "plain", "source_camera_hidden", "allowed_indirect"),
    "gn_mesh": ("indirect", "holdout"),
    "instance_mesh": ("indirect", "holdout", "placement_camera_hidden", "shared_with_visible"),
    "instance_light": ("indirect", "placement_camera_hidden", "plain",
                       "source_camera_hidden", "zero_power"),
}
for case, modes in cases.items():
    for mode in modes:
        active = case, mode
        bpy.ops.wm.read_factory_settings(use_empty=False)
        bpy.utils.register_class(HSRVisibilityGraphOnly)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        setup(scene, case, mode)
        bpy.context.view_layer.update()
        if mode == "allowed_indirect":
            os.environ["MITSUBA_BLENDER_ALLOW_LOSS"] = "emitter_camera_visibility"
        try:
            rows.append(graph_check(bpy.context.evaluated_depsgraph_get(), *active))
            scene.render.engine = HSRVisibilityGraphOnly.bl_idname
            bpy.ops.render.render()
        finally:
            os.environ.pop("MITSUBA_BLENDER_ALLOW_LOSS", None)
            bpy.utils.unregister_class(HSRVisibilityGraphOnly)

guard = os.environ.get("HSR_EXPECT_EMITTER_GUARD", "1") == "1"
assert len(rows) == 38, rows
for item in rows:
    fixture, mode = item["fixture"], item["mode"]
    if fixture == "gn_pointcloud":
        assert item["contributing_pointcloud"] == (mode != "indirect"), item
        expected = {"indirect": None, "holdout": "holdout", "plain": "pointcloud_omitted"}[mode]
    elif mode == "holdout":
        expected = "holdout" if guard or fixture != "instance_mesh" else None
    elif guard and mode in {"indirect", "placement_camera_hidden", "shared_with_visible"}:
        expected = "emitter_camera_visibility"
    else:
        expected = None
    assert item["strict_loss"] == expected, item
    if mode == "allowed_indirect":
        assert item["allowed_losses"] == ({"emitter_camera_visibility": 1} if guard else {}), item
    if mode == "source_camera_hidden":
        assert item["emitter_shapes_visibility"] == ["secondary"], item
    if mode == "zero_power":
        assert item["emitter_shapes_visibility"] == [], item
