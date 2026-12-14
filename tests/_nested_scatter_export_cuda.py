"""Substitute the packed Blender export for the direct nested-scattering arm."""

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


root = Path(__file__).resolve().parents[1]
scatter_replay = Path(os.environ["NESTED_SCATTER_REPLAY"])
sys.path[:0] = [str(root), str(scatter_replay)]
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.plugins import register_plugins
from scatter_fixture import CASES, EXTENT, INTENSITY, LIGHT, MITSUBA_SEEDS, NEAR, SIGMA_S_A, SIGMA_T_A, SIGMA_T_B, SPP, WIDTH

assert bpy.app.version[:3] == (5, 3, 1)
out = Path(os.environ["NESTED_OUT"])
preflight = os.environ.get("NESTED_PREFLIGHT") == "1"
mi.set_variant("scalar_rgb" if preflight else "cuda_ad_rgb")
register_plugins()
if not preflight:
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA

# Reuse the exact authored Cycles geometry, point light and volume settings.
os.environ["NESTED_PREFLIGHT"] = "1"
fixture = runpy.run_path(str(scatter_replay / "cycles_scatter.py"))
scene, owners, set_medium = (fixture[key] for key in ("scene", "owners", "set_medium"))
camera = scene.camera


def typed(nodes, name):
    entry, = [e for e in nodes.values() if isinstance(e, dict) and e.get("type") == name]
    return entry


def rgb(value):
    return np.asarray(value["value"] if isinstance(value, dict) else value)


def march_camera(loaded):
    (sensor,) = loaded.sensors()
    assert sensor.get_medium() is None
    direction = camera.matrix_world.to_3x3() @ Vector((0., 0., -1.))
    maximum = 0.
    for u, v in ((0., 0.), (0., 1.), (1., 0.), (1., 1.), (.5, .5), (.125, .375)):
        ray, _ = sensor.sample_ray(0., .5, (u, v), (.5, .5))
        location = camera.matrix_world @ Vector(((u - .5) * EXTENT, (.5 - v) * EXTENT, -NEAR))
        maximum = max(maximum, float(abs(np.asarray(ray.o).ravel() - location).max()))
        np.testing.assert_allclose(np.asarray(ray.d).ravel(), direction, atol=1e-6, rtol=0.)
        np.testing.assert_allclose(np.asarray(ray.maxt), camera.data.clip_end - NEAR, atol=1e-7, rtol=0.)
    assert maximum < 1e-6
    return maximum


def render(loaded, name):
    assert not preflight and mi.variant() == "cuda_ad_rgb" and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    frames = [np.array(mi.render(loaded, spp=SPP, seed=s), copy=True) for s in MITSUBA_SEEDS]
    assert np.shape(frames) == (len(MITSUBA_SEEDS), WIDTH, WIDTH, 3) and np.isfinite(frames).all()
    np.save(out / f"{name}-mitsuba.npy", frames)


summary = {}
for case, local_scattering in CASES.items():
    set_medium(owners["Child"], SIGMA_T_B, local_scattering)
    bpy.context.view_layer.update()
    converter = SceneConverter(render=True, fail_on_scene_loss=True, use_nested_isotropic_scattering=True)
    converter.export_ctx.export_ids = True
    converter.set_path(str(out / case / "scatter.xml"))
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    assert not converter.export_ctx.accepted_losses
    nodes = converter.scene_dict()

    integrator = typed(nodes, "volpath")
    assert integrator["cycles_lobe_limits"] and integrator["volume_max_depth"] == 0
    assert integrator["max_depth"] == 10 and integrator["transparent_max_depth"] == 8
    sensor_params = typed(nodes, "orthographic")
    film = sensor_params["film"]
    assert film["width"] == film["height"] == WIDTH and film["rfilter"] == {"type": "box"}
    assert "medium" not in sensor_params and "aperture_radius" not in sensor_params
    lamp = typed(nodes, "point")
    np.testing.assert_allclose(lamp["position"], LIGHT, atol=1e-7, rtol=0.)
    np.testing.assert_allclose(rgb(lamp["intensity"]), INTENSITY, atol=1e-6, rtol=0.)

    physical_shapes = [node for node in nodes.values() if isinstance(node, dict) and "interior" in node]
    parent, = [node for node in physical_shapes if "exterior" not in node]
    child, = [node for node in physical_shapes if node.get("exterior") == parent["interior"]]
    assert parent["type"] == child["type"] == "packed"
    region_a = parent["interior"]["id"]
    region_ab = child["interior"]["id"]
    regions = {
        region_a: (SIGMA_T_A, SIGMA_S_A),
        region_ab: (SIGMA_T_A + SIGMA_T_B, SIGMA_S_A + local_scattering),
    }
    for region, (want_t, want_s) in regions.items():
        medium = nodes[region]
        assert medium.get("sample_emitters", True) and medium["phase"] == {"type": "isotropic"}
        sigma_t = medium["scale"] * rgb(medium["sigma_t"])
        sigma_s = sigma_t * rgb(medium["albedo"])
        np.testing.assert_allclose(sigma_t, want_t, atol=0., rtol=1e-6)
        np.testing.assert_allclose(sigma_s, want_s, atol=0., rtol=1e-6)
    loaded = converter.dict_to_scene()
    maximum = march_camera(loaded)
    summary[case] = dict(camera_max_origin_error=maximum, volume_max_depth=integrator["volume_max_depth"])
    if not preflight:
        render(loaded, case)
    del loaded

    if case == "b_scattering_child":
        disabled = {**nodes, **{key: {**nodes[key], "sample_emitters": False} for key in regions}}
        loaded_disabled = mi.load_dict(disabled)
        if not preflight:
            render(loaded_disabled, "c_no_emitter_sampling")
        del loaded_disabled

(out / ("camera_host.json" if preflight else "camera_cuda.json")).write_text(json.dumps(summary, indent=2) + "\n")
if not preflight:
    (out / "mitsuba-device.json").write_text(json.dumps(dict(
        variant=mi.variant(), mitsuba=mi.__file__, drjit=dr.__file__,
    ), indent=2) + "\n")
print("NESTED SCATTER EXPORT HOST PREFLIGHT PASSED" if preflight else "NESTED SCATTER EXPORT CUDA COMPLETE", flush=True)
