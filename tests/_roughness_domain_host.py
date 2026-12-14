"""Replay linked Blender roughness without rendering, using the scalar Field evaluator."""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import mitsuba as mi


NODE_TYPES = {
    "principled": "ShaderNodeBsdfPrincipled",
    "glossy": "ShaderNodeBsdfGlossy",
    "glass": "ShaderNodeBsdfGlass",
}
UVS = (0., .45, 1.)
CONSTANTS = {"linked_in_range": .4, "linked_negative": -.5, "linked_above_one": 1.5}


def material(kind, mode):
    mat = bpy.data.materials.new(f"{kind}-{mode}")
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node = tree.nodes.new(NODE_TYPES[kind])
    if kind != "principled":
        node.distribution = "GGX"
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(node.outputs[0], output.inputs["Surface"])
    socket = node.inputs["Roughness"]
    socket.default_value = .4
    if mode in CONSTANTS:
        value = tree.nodes.new("ShaderNodeValue")
        value.outputs[0].default_value = CONSTANTS[mode]
        tree.links.new(value.outputs[0], socket)
    if mode == "spatial_link":
        uv = tree.nodes.new("ShaderNodeTexCoord")
        separate = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(uv.outputs["UV"], separate.inputs[0])
        mapped = tree.nodes.new("ShaderNodeMath")
        mapped.operation = "MULTIPLY_ADD"
        tree.links.new(separate.outputs["X"], mapped.inputs[0])
        mapped.inputs[1].default_value = 2.
        mapped.inputs[2].default_value = -.5
        tree.links.new(mapped.outputs[0], socket)
    return mat


def expected(kind, mode, baseline):
    param_is_alpha = kind != "principled"
    values = [2 * u - .5 for u in UVS] if mode == "spatial_link" else [CONSTANTS.get(mode, .4)]
    if not baseline:
        values = [min(max(value, 0.), 1.) for value in values]
    elif param_is_alpha and mode == "spatial_link":
        values = [max(value, 0.) for value in values]
    return [v * v if param_is_alpha else v for v in values]


def probe(kind, mode, baseline):
    from mitsuba_blender.io.exporter import SceneConverter
    from mitsuba_blender.convert.export.materials import convert_material

    ctx = SceneConverter(fail_on_scene_loss=True, use_cycles_surface=False).export_ctx
    ctx.fail_on_scene_loss = True
    converted = convert_material(ctx, material(kind, mode))["bsdf"]
    assert not ctx.warnings and not ctx.accepted_losses
    mi.load_dict(converted)
    if converted["type"] == "twosided":
        converted = converted["bsdf"]
    key = "roughness" if kind == "principled" else "alpha"
    value = converted.get(key)
    if isinstance(value, dict):
        field = mi.load_dict(value)
        si = mi.SurfaceInteraction3f()
        actual = []
        for u in UVS:
            si.uv = mi.Point2f(u, .5)
            actual.append(float(field.eval_1(si)))
    elif value is None:
        assert converted["type"] == {"glossy": "conductor", "glass": "dielectric"}[kind]
        actual = [0.]
    else:
        actual = [float(value)]
    target = expected(kind, mode, baseline)
    assert len(actual) == len(target) and all(
        math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
        for a, b in zip(actual, target, strict=True)
    ), (kind, mode, actual, target)
    return {"node": kind, "input": mode, "closure": converted["type"], "property": key,
            "sampled_values": actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expect-baseline", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    mi.set_variant("scalar_rgb")
    rows = [probe(kind, mode, args.expect_baseline) for kind in NODE_TYPES
            for mode in ("socket", *CONSTANTS, "spatial_link")]
    args.output.write_text(json.dumps({
        "blender": bpy.app.version_string,
        "variant": mi.variant(),
        "baseline": args.expect_baseline,
        "spatial_uv_x": UVS,
        "controls": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
