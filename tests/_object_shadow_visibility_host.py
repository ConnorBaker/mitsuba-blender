"""Export-only Blender checks for native and fallback object shadow visibility."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import bpy


REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), os.environ["MI_SITE_PACKAGES"]]
import mitsuba as mi

mi.set_variant("llvm_ad_rgb")
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.convert import ConversionError
from mitsuba_blender.convert.export import media
from mitsuba_blender.convert.export.materials import visibility
from mitsuba_blender.plugins import register_plugins

register_plugins()


def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    result = bpy.context.scene
    result.render.engine = "CYCLES"
    camera = bpy.data.cameras.new("Camera")
    result.camera = bpy.data.objects.new("Camera", camera)
    result.collection.objects.link(result.camera)
    return result


def mat(name, glass=False, shadow_transparent=False, emissive=False):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    out = tree.get_output_node("CYCLES")
    if glass:
        tree.nodes.remove(shader)
        shader = tree.nodes.new("ShaderNodeBsdfGlass")
        shader.inputs["Roughness"].default_value = 0.0
        tree.links.new(shader.outputs["BSDF"], out.inputs["Surface"])
    if emissive:
        tree.nodes.remove(shader)
        shader = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(shader.outputs["Emission"], out.inputs["Surface"])
    if shadow_transparent:
        switch = tree.nodes.new("ShaderNodeMixShader")
        light_path = tree.nodes.new("ShaderNodeLightPath")
        clear = tree.nodes.new("ShaderNodeBsdfTransparent")
        tree.links.new(light_path.outputs["Is Shadow Ray"], switch.inputs[0])
        tree.links.new(shader.outputs["BSDF"], switch.inputs[1])
        tree.links.new(clear.outputs["BSDF"], switch.inputs[2])
        tree.links.new(switch.outputs[0], out.inputs["Surface"])
    return material


def plane(collection, name, material=None, *, shadow=True, camera=True, bounce=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)], [], [(0, 1, 2)])
    if material is not None:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.visible_camera = camera
    obj.visible_diffuse = obj.visible_glossy = obj.visible_transmission = bounce
    obj.visible_volume_scatter = obj.visible_raycast = bounce
    obj.visible_shadow = shadow
    return obj


def export(destination, *, paired=False):
    destination.mkdir()
    converter = SceneConverter(render=True, use_cycles_surface=paired, fail_on_scene_loss=True)
    converter.export_ctx.strict = True
    converter.set_path(str(destination / "scene.xml"))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    converter.dict_to_xml(str(destination / "scene.xml"))
    return converter


def parts(ctx):
    direct = [n for n in ctx.scene_data.values() if isinstance(n, dict) and n.get("type") == "packed"]
    entries = [n for n in ctx.scene_data.values() if isinstance(n, dict) and n.get("type") == "instance"]
    instanced = []
    for entry in entries:
        group = ctx.scene_data[entry["shape"]["id"]]
        assert group["type"] == "shapegroup"
        instanced.extend(n for n in group.values() if isinstance(n, dict) and n.get("type") == "packed")
    return direct, instanced


def shader_definition(ctx, shape):
    return ctx.data_get(shape["bsdf"]["id"])


def direct_controls(root):
    s = scene()
    plain = mat("Default")
    pane = mat("Pane", glass=True)
    event = mat("ShadowEvent", shadow_transparent=True)
    emissive = mat("Emission", emissive=True)
    plane(s.collection, "Casts", plain)
    plane(s.collection, "Excluded", plain, shadow=False)
    plane(s.collection, "Glass", pane, shadow=False)
    plane(s.collection, "ShaderCasts", event)
    plane(s.collection, "ShaderExcluded", event, shadow=False)
    plane(s.collection, "CameraOnly", mat("CameraOnly"), shadow=False, bounce=False)
    plane(s.collection, "Ignored", mat("Ignored"), shadow=False, camera=False, bounce=False)
    plane(s.collection, "NoSlots", shadow=False)
    plane(s.collection, "Emitter", emissive, shadow=False)

    native = export(root / "native").export_ctx
    native_parts, instanced = parts(native)
    assert not instanced and len(native_parts) == 8
    expected = {
        "mat-Default": [None, False],
        "mat-Pane": [False],
        "mat-ShadowEvent": [None, False],
        "mat-CameraOnly": [None],
        "default-bsdf": [False],
        "mat-Emission": [False],
    }
    for shader, flags in expected.items():
        matching = [part for part in native_parts if part["bsdf"]["id"] == shader]
        assert sorted((part.get("visible_shadow") for part in matching), key=str) == sorted(flags, key=str)
    camera_only, = [n for n in native_parts if n["bsdf"]["id"] == "mat-CameraOnly"]
    assert camera_only["visibility"] == "primary"
    native_glass, = [n for n in native_parts if n["bsdf"]["id"] == "mat-Pane"]
    assert "visibility" not in native_glass
    native_emitter, = [n for n in native_parts if n["bsdf"]["id"] == "mat-Emission"]
    assert native_emitter["emitter"]["type"] == "area"
    shader_params = native.data_get("mat-ShadowEvent")
    assert shader_params["type"] == "mask"
    assert "Is Shadow Ray" in str(shader_params["opacity"])
    assert not any(name.endswith("-shadowless") for name in native.scene_data)
    xml_shapes = ET.parse(root / "native/scene.xml").findall("./shape")
    assert sum(n.find("boolean[@name='visible_shadow']") is not None for n in xml_shapes) == 5

    with patch.object(visibility, "native_object_shadow_visibility", return_value=False):
        legacy = export(root / "legacy").export_ctx
    legacy_parts, instanced = parts(legacy)
    assert not instanced and len(legacy_parts) == 8
    assert all("visible_shadow" not in n for n in legacy_parts)
    legacy_glass, = [n for n in legacy_parts if n["bsdf"]["id"] == "mat-Pane"]
    assert legacy_glass["visibility"] == "primary"
    legacy_shader, = [n for n in legacy_parts if n["bsdf"]["id"] == "mat-ShadowEvent-shadowless"]
    assert shader_definition(legacy, legacy_shader)["bsdf"]["id"] == "mat-ShadowEvent"
    assert legacy.data_get("mat-ShadowEvent") == shader_params
    ordinary, = [n for n in legacy_parts if n["bsdf"]["id"] == "mat-Default"]
    native_ordinary, = [n for n in native_parts if n["bsdf"]["id"] == "mat-Default"
                        and "visible_shadow" not in n]
    assert {k: v for k, v in ordinary.items() if k != "to_world"} == {
        k: v for k, v in native_ordinary.items() if k != "to_world"}
    paired = export(root / "paired", paired=True).export_ctx
    paired_parts, instanced = parts(paired)
    assert not instanced and len(paired_parts) == len(native_parts)
    assert paired.data_get("mat-Default")["type"] == "blender_principled"
    assert paired.data_get("mat-Pane")["type"] == "blender_glass"
    paired_shader = paired.data_get("mat-ShadowEvent")
    assert paired_shader["type"] == "mask" and "Is Shadow Ray" in str(paired_shader["opacity"])
    assert sum(part.get("visible_shadow") is False for part in paired_parts) == 5
    return {"direct_mesh_parts": len(native_parts), "native_shadow_exclusions": 5,
            "serialized_shadow_exclusions": 5, "shader_proxy_preserved": True,
            "unsupported_runtime_keeps_fallback": True, "ignored_mesh_omitted": True,
            "paired_principled_and_glass": True}


def instance_controls(root):
    s = scene()
    source = bpy.data.collections.new("Source")
    plane(source, "SourceMesh", mat("Shared"))
    plane(source, "OnlyShadow", mat("OnlyShadow"), camera=False, bounce=False)
    flags = (True, False, False)
    for i, flag in enumerate(flags):
        empty = bpy.data.objects.new(f"Placement {i}", None)
        empty.instance_type = "COLLECTION"
        empty.instance_collection = source
        empty.location.x = i * 3
        empty.visible_shadow = flag
        s.collection.objects.link(empty)
    ctx = export(root / "instances").export_ctx
    plain, instanced = parts(ctx)
    assert {node["bsdf"]["id"] for node in plain} == {"mat-Shared", "mat-OnlyShadow"}
    assert all("visible_shadow" not in node for node in plain)
    assert len(instanced) == 2
    assert all(node["visible_shadow"] is False and node["bsdf"]["id"] == "mat-Shared"
               for node in instanced)
    assert instanced[0] is instanced[1]
    return {"unrestricted_plain_shapes": len(plain), "restricted_linked_instances": len(instanced),
            "restricted_instances_share_shape_group": True, "shadow_only_instances_omitted": True}


def main():
    destination = Path(sys.argv[sys.argv.index("--") + 1])
    destination.mkdir(exist_ok=False)
    allowed = {"type": "aov", "child": {"type": "volpath"}}
    mixed = {"type": "aov", "path": {"type": "path"}, "direct": {"type": "direct"}}
    assert visibility.native_object_shadow_visibility(SimpleNamespace(shader_integrator=allowed))
    assert not visibility.native_object_shadow_visibility(SimpleNamespace(shader_integrator=mixed))
    shape = mi.load_dict({"type": "rectangle", "visible_shadow": False})
    assert shape.visibility_mask() & int(mi.RayMask.Shadow) == 0
    try:
        media.check_visibility(SimpleNamespace(name="Volume"), visible_shadow=False)
    except ConversionError as error:
        assert "selective volume boundary visibility is unsupported" in str(error)
    else:
        raise AssertionError("Ignored medium boundary was accepted")
    report = {"blender": bpy.app.version_string, "variant": mi.variant(), "runtime": mi.__file__,
              "direct": direct_controls(destination), "instanced": instance_controls(destination),
              "mixed_integrator_rejected": True, "volume_boundary_guarded": True}
    (destination / "host.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
