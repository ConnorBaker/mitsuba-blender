"""A named layer must survive welding, packing and GPU shading."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _uv_layers(scene, choice):
    mat, shader = _surface(scene)
    tree = mat.node_tree
    mesh = bpy.data.objects["Cube"].data
    # The names collide under a non-word-to-underscore sanitizer.
    active = mesh.uv_layers[0]
    active.name = "Paint.A"
    mesh.uv_layers.new(name="Paint A")
    mesh.uv_layers.new(name="Unused")
    mesh.uv_layers["Paint.A"].active_render = True
    mesh.uv_layers.active_index = len(mesh.uv_layers) - 1
    for name, uv in (("Paint.A", (.25, .75)), ("Paint A", (.75, .25)),
                     ("Unused", (.25, .25))):
        mesh.uv_layers[name].uv.foreach_set("vector", np.tile(np.array(uv, dtype="f4"), len(mesh.loops)))
    mesh.update()
    coords = tree.nodes.new("ShaderNodeUVMap")
    coords.uv_map = choice
    # Every quadrant differs from each of its neighbors. In Blender the
    # first row of the array represents the bottom of the image.
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.interpolation = "Closest"
    image = bpy.data.images.new("Tiles", width=8, height=8, alpha=True, float_buffer=True)
    image.colorspace_settings.interop_id = "data"
    pixels = np.full((8, 8, 4), [.1, .2, .3, 1.], dtype="f4")
    pixels[:4, 4:, :3] = (.2, .8, .1)
    pixels[4:, :4, :3] = (.9, .1, .6)
    image.pixels.foreach_set(pixels.ravel())
    tex.image = image
    tree.links.new(coords.outputs["UV"], tex.inputs["Vector"])
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return tree, shader


@pytest.mark.parametrize(("choice", "expected"), [
    ("Paint A", [.2, .8, .1]),
    ("Paint.A", [.9, .1, .6]),
    ("", [.9, .1, .6]),
])
def test_named_uv_image(hsr_cuda_scene, tmp_path, choice, expected):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    _uv_layers(scene, choice)
    converter = _export(exporter, tmp_path)
    mapping = converter.scene_dict()["mat-Surface"]["base_color"]
    assert (mapping["type"] == "uv_wrapper") == bool(choice)
    if choice:
        assert mapping["uv"]["type"] == "blender_uv"
        assert mapping["uv"]["uv_set"].startswith("vertex_hsr_uv_")
        mapping = dict(mapping, input=dict(mapping["input"]))
    image = mapping["input"] if choice else dict(mapping)
    image["filename"] = str(tmp_path / image["filename"])
    field = mi.load_dict(mapping if choice else image)
    loaded = converter.dict_to_scene()
    ray, _ = loaded.sensors()[0].sample_ray(0., .5, [.5, .5], [.5, .5])
    si = loaded.ray_intersect(ray)
    assert bool(si.is_valid()[0])
    np.testing.assert_allclose(np.asarray(si.uv).ravel(), [.25, .75], atol=1.e-6)
    np.testing.assert_allclose(np.asarray(field.eval_3(si)).ravel(), expected, atol=2.e-5)
    assert mi.variant() == "cuda_ad_rgb"
    image = np.asarray(mi.render(loaded, spp=4, seed=71))
    assert np.isfinite(image).all() and image[24, 32, :3].max() > 0


def test_missing_uv_refuses_to_substitute(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    _uv_layers(scene, "No such UV")
    with pytest.raises(exporter.export_context.ExportLoss, match="missing_uv_layer"):
        _export(exporter, tmp_path)


def test_two_named_uvs_share_a_mesh(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    tree, shader = _uv_layers(scene, "Paint A")
    coords = tree.nodes.new("ShaderNodeUVMap")
    coords.uv_map = "Paint.A"
    tree.links.new(coords.outputs["UV"], shader.inputs["Specular Tint"])
    converter = _export(exporter, tmp_path)
    material = converter.scene_dict()["mat-Surface"]
    a, b = material["base_color"]["uv"], material["spec_tint"]
    assert a["uv_set"] != b["uv_set"]
    loaded = converter.dict_to_scene()
    ray, _ = loaded.sensors()[0].sample_ray(0., .5, [.5, .5], [.5, .5])
    si = loaded.ray_intersect(ray)
    for params, expected in ((a, [.75, .25, 0.]), (b, [.25, .75, 0.])):
        field = mi.load_dict(params)
        np.testing.assert_allclose(np.asarray(field.eval_3(si)).ravel(), expected, atol=1.e-6)


def test_named_uv_on_sampled_light(hsr_cuda_scene, tmp_path, mi_addon):
    import drjit as dr
    import mitsuba as mi
    import mitsuba.python as backend

    exporter, scene = hsr_cuda_scene
    # A finite-radius point light is also exported as an emitting shape.
    # Leave the textured mesh as the only emitter for this estimator test.
    bpy.data.objects["Light"].hide_render = True
    tree, shader = _uv_layers(scene, "Paint A")
    tree.links.new(shader.inputs["Base Color"].links[0].from_socket,
                   shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 1.
    if not getattr(backend, "AREA_MESH_ATTRIBUTES", False):
        import importlib
        error = importlib.import_module(f"{mi_addon}.convert").ConversionError
        with pytest.raises(error, match="per-vertex attributes"):
            _export(exporter, tmp_path)
        return
    converter = _export(exporter, tmp_path)
    loaded = converter.dict_to_scene()
    lamp, = [s.emitter() for s in loaded.shapes() if s.is_emitter()]
    it = dr.zeros(mi.Interaction3f)
    it.p = mi.Point3f(2., 3., 4.)
    u = mi.Point2f(dr.linspace(mi.Float, .05, .95, 16),
                   dr.linspace(mi.Float, .07, .93, 16))
    ds, weight = lamp.sample_direction(it, u)
    active = ds.pdf > 0.
    assert dr.any(active)
    expected = dr.select(active, mi.Color3f(.2, .8, .1), 0.)
    dr.assert_allclose(weight * ds.pdf, expected, atol=2.e-5)
    dr.assert_allclose(lamp.eval_direction(it, ds), expected, atol=2.e-5)
