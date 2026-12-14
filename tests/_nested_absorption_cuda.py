"""Render the Beer–Lambert fixture through the actual packed mesh exporter."""

import json
import os
from pathlib import Path
import runpy
import sys

import bpy
import drjit as dr
from mathutils import Vector
import mitsuba as mi
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.plugins import register_plugins

assert bpy.app.version[:3] == (5, 3, 1)
replay = Path(os.environ["NESTED_REPLAY"])
out = Path(os.environ["NESTED_OUT"])
preflight = os.environ.get("NESTED_PREFLIGHT") == "1"
mi.set_variant("scalar_rgb" if preflight else "cuda_ad_rgb")
register_plugins()
if not preflight:
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA

# Author the exact Blender scene behind the saved Cycles OptiX draws.
# The original program's preflight authors it without a Cycles render.
os.environ["NESTED_PREFLIGHT"] = "1"
fixture = runpy.run_path(str(replay / "cycles_nested.py"))
scene, camera, camdata, world, vacuum = (fixture[key] for key in ("scene", "camera", "camdata", "world", "vacuum"))
from nested_fixture import A, B, CASES, MITSUBA_SEEDS, NEAR, SPP, WIDTH, WORLD


def check_camera(loaded, params, extent):
    (sensor,) = loaded.sensors()
    film = params["film"]
    assert film["width"] == film["height"] == WIDTH and film["rfilter"] == {"type": "box"}
    assert film.get("crop_width", WIDTH) == film.get("crop_height", WIDTH) == WIDTH
    assert film.get("crop_offset_x", 0) == film.get("crop_offset_y", 0) == 0
    assert params["near_clip"] == NEAR and "aperture_radius" not in params
    wanted_direction = camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    max_origin_error = 0.0
    max_direction_error = 0.0
    for u, v in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5), (0.125, 0.375)):
        ray, weight = sensor.sample_ray(0.0, 0.5, (u, v), (0.5, 0.5))
        want = camera.matrix_world @ Vector(((u - 0.5) * extent, (0.5 - v) * extent, -NEAR))
        max_origin_error = max(max_origin_error, float(np.max(abs(np.asarray(ray.o).ravel() - want))))
        max_direction_error = max(max_direction_error, float(np.max(abs(np.asarray(ray.d).ravel() - wanted_direction))))
        np.testing.assert_allclose(np.asarray(ray.maxt), camdata.clip_end - NEAR, atol=1e-7, rtol=0)
        np.testing.assert_allclose(np.asarray(weight), 1.0, atol=1e-7, rtol=0)
    assert max_origin_error < 1e-6 and max_direction_error < 1e-6
    return sensor, dict(max_origin_error=max_origin_error, max_direction_error=max_direction_error)


def sigma(entry):
    color = entry["sigma_t"]
    return entry["scale"] * np.asarray(color["value"] if isinstance(color, dict) else color)


def render(loaded, name):
    assert not preflight and mi.variant() == "cuda_ad_rgb" and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    frames = [np.array(mi.render(loaded, spp=SPP, seed=s), copy=True) for s in MITSUBA_SEEDS]
    assert np.shape(frames) == (len(MITSUBA_SEEDS), WIDTH, WIDTH, 3) and np.isfinite(frames).all()
    np.save(out / f"{name}-mitsuba.npy", frames)


summary = {}
for name, (z, extent, initial, with_world) in CASES.items():
    camera.location.z, camdata.ortho_scale = z, extent
    scene.world = world if with_world else vacuum
    bpy.context.view_layer.update()
    converter = SceneConverter(render=True, fail_on_scene_loss=True, use_nested_absorption=True)
    converter.export_ctx.export_ids = True
    converter.set_path(str(out / name / "scene.xml"))
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    assert not converter.export_ctx.accepted_losses
    nodes = converter.scene_dict()
    media_entries = [(key, entry) for key, entry in nodes.items() if isinstance(entry, dict) and 'interior' in entry]
    ((parent_key, parent), (child_key, child)), = [
        (outer, inner) for outer in media_entries for inner in media_entries
        if outer[0] != inner[0] and outer[1]['interior'] == inner[1].get('exterior')
    ]
    camera_entry, = (entry for entry in nodes.values() if isinstance(entry, dict) and entry.get('type') == 'orthographic')
    assert parent["type"] == child["type"] == "packed"
    assert child["exterior"] == parent["interior"]
    world_sigma = WORLD if with_world else np.zeros(3)
    assert bool(parent.get("exterior")) == with_world
    for ref, want in ((parent["interior"], world_sigma + A), (child["interior"], world_sigma + A + B)):
        np.testing.assert_allclose(sigma(nodes[ref["id"]]), want, atol=0.0, rtol=1e-6)
    if with_world:
        np.testing.assert_allclose(sigma(nodes[parent["exterior"]["id"]]), WORLD, atol=0.0, rtol=1e-6)
    medium_ref = dict(world=parent.get("exterior"), region_a=parent["interior"], region_ab=child["interior"])[initial]
    assert camera_entry.get("medium") == medium_ref
    loaded = converter.dict_to_scene()
    sensor, summary[name] = check_camera(loaded, camera_entry, extent)
    medium = sensor.get_medium()
    assert (medium is None if medium_ref is None else medium.id() == medium_ref["id"])
    summary[name].update(initial_region=initial, world_absorption=with_world,
                         parent_entry=parent_key, child_entry=child_key)
    if not preflight:
        render(loaded, name)
    del sensor, loaded

    if name == "outside_world":
        # Change only the child's references on the very same exported
        # geometry. This deliberately loses A on entry and on exit.
        bad_medium = WORLD + B
        scale = float(bad_medium.max())
        bad = {**nodes, "independent-child": dict(type="homogeneous", scale=scale, albedo=0.0,
                                                  sigma_t=dict(type="rgb", value=(bad_medium / scale).tolist()))}
        bad[child_key] = {**child, "exterior": parent["exterior"],
                             "interior": dict(type="ref", id="independent-child")}
        loaded_bad = mi.load_dict(bad)
        if not preflight:
            render(loaded_bad, "outside_world_independent")
        del loaded_bad

(out / ("camera_host.json" if preflight else "camera_cuda.json")).write_text(json.dumps(summary, indent=2) + "\n")
if not preflight:
    (out / "mitsuba-device.json").write_text(json.dumps(dict(
        variant=mi.variant(), mitsuba=mi.__file__, drjit=dr.__file__,
    ), indent=2) + "\n")
print("NESTED EXPORT HOST PREFLIGHT PASSED" if preflight else "NESTED EXPORT CUDA RENDER COMPLETE", flush=True)
