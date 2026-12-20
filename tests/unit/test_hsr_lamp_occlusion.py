"""Cycles lamp proxies never participate in AO. Meshes follow their shadow switch."""

import bpy
import pytest

from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface


@pytest.mark.parametrize("emissive", [True, False])
@pytest.mark.parametrize("visible", [True, False])
def test_lamp_and_mesh_occlusion(hsr_cuda_scene, tmp_path, emissive, visible):
    import drjit as dr
    import mitsuba as mi
    from mitsuba.python.plugins.textures import ambient_occlusion as ao

    exporter, scene = hsr_cuda_scene
    _surface(scene, "ShaderNodeEmission" if emissive else "ShaderNodeBsdfPrincipled")
    scene.mitsuba.use_cycles_path = True
    bpy.data.objects["Cube"].visible_shadow = visible
    light = bpy.data.objects["Light"]
    light.data.type = "AREA"
    light.location = (0, 0, 5)
    converter = _export(exporter, tmp_path)
    lamp, = _nodes(converter, "rectangle")
    assert lamp["visible_shadow"] is False
    cube, = _nodes(converter, "packed")
    assert ("emitter" in cube) == emissive
    assert cube.get("visible_shadow", True) == visible

    loaded = converter.dict_to_scene()
    tex = mi.load_dict({"type": "ambient_occlusion", "channel": "AO",
                        "distance": 2., "samples": 8})
    # Every direction from inside the cube intersects it within two units.
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(0.)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    with ao.bound_scene(loaded):
        dr.assert_allclose(tex.eval_1(si), float(not visible))
    ray = mi.Ray3f([0, 0, 0], [0, 0, 1])
    dr.assert_allclose(loaded.ray_intersect_preliminary(ray).t, 1.)
