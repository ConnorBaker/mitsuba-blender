"""Enable interior transport only after selection of a compatible surface integrator."""

import pytest
from importlib import import_module
from test_light_export import make_light


@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("kind,path,compatible", [
    ("path", True, True), ("path", False, False), ("path", None, False), ("direct", True, False),
    ("volpath", True, False), ("volpathmis", True, False),
])
def test_spherical_spot_integrator(hsr_cuda_scene, mi_addon, tmp_path, kind, path, compatible, spectral):
    import mitsuba as mi
    if not hasattr(mi.EmitterFlags, "CyclesSpotInterior"):
        pytest.skip("Requires native spotlight interior support")
    exporter, _ = hsr_cuda_scene
    lights = import_module(f"{mi_addon}.convert.export.lights")
    export_ctx = exporter.export_context.ExportContext()
    export_ctx.directory = str(tmp_path)
    if path is not None:
        export_ctx.use_cycles_path = path
    export_ctx.reconstruct_rgb_spectra = spectral
    export_ctx.shader_integrator = {"type": "path"}
    obj = make_light("SPOT", location=(0., 0., 1.), shadow_soft_size=.3)
    obj.data.use_soft_falloff = False
    spot = lights.convert_light(export_ctx, obj)
    assert spot["type"] == "sphere" and spot["bsdf"]["type"] == "null"
    assert "cycles_spot_interior" not in spot["emitter"]
    export_ctx.shader_integrator["type"] = kind
    export_ctx.finalize_lights()
    assert spot["emitter"].get("cycles_spot_interior", False) == (compatible and not spectral)
    assert not export_ctx.finite_spots


@pytest.mark.parametrize("kind,radius,soft", [
    ("SPOT", 0., False), ("SPOT", .3, True),
    ("POINT", .3, False), ("POINT", .3, True),
    ("POINT", 0., True), ("AREA", 0., True), ("SUN", 0., True),
])
def test_other_lights_are_unchanged(hsr_cuda_scene, mi_addon, tmp_path, kind, radius, soft):
    exporter, _ = hsr_cuda_scene
    lights = import_module(f"{mi_addon}.convert.export.lights")
    ctx = exporter.export_context.ExportContext()
    ctx.directory = str(tmp_path)
    ctx.use_cycles_path = True
    ctx.reconstruct_rgb_spectra = False
    ctx.shader_integrator = {"type": "path"}
    obj = make_light(kind, location=(0., 0., 1.))
    if kind in {"SPOT", "POINT"}:
        obj.data.shadow_soft_size = radius
        obj.data.use_soft_falloff = soft
    item = lights.convert_light(ctx, obj)
    assert item and not ctx.finite_spots
    ctx.finalize_lights()
    assert "cycles_spot_interior" not in item.get("emitter", item)
