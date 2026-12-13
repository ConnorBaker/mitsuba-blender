"""Controlled paired-renderer checks using Blender and real CUDA resources."""

import bpy
import numpy as np
import pytest
from mathutils import Vector


def _export(exporter, path, *, render=True, converter=None):
    if converter is None:
        converter = exporter.SceneConverter(render=render, fail_on_scene_loss=True)
    converter.set_path(str(path / 'scene.xml'))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    assert converter.export_ctx.packed_file is None
    return converter


def _nodes(converter, *kinds):
    return [v for v in converter.export_ctx.scene_data.values()
            if isinstance(v, dict) and v['type'] in kinds]


def test_distinct_evaluated_geometry_sharing_one_material(hsr_cuda_scene, tmp_path):
    """One linked pair and a different mesh with the same material slots."""
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    cube = bpy.data.objects['Cube']
    linked = cube.copy()
    linked.location.x = -4.
    scene.collection.objects.link(linked)
    unique = cube.copy()
    unique.data = cube.data.copy()
    for vertex in unique.data.vertices:
        vertex.co.z *= 2.
    unique.location.x = 4.
    scene.collection.objects.link(unique)
    converter = _export(exporter, tmp_path)
    assert len(_nodes(converter, 'instance')) == 2
    assert len(_nodes(converter, 'shapegroup')) == 1
    assert len(_nodes(converter, 'packed')) == 1
    with converter.bound_scene() as loaded:
        for x, z in [(-4., 1.), (0., 1.), (4., 2.)]:
            hit = loaded.ray_intersect(mi.Ray3f([x, 0., 5.], [0., 0., -1.]))
            assert bool(hit.is_valid()[0])
            assert hit.p.z[0] == pytest.approx(z, abs=1.e-5)


def _sensor(converter):
    sensor, = _nodes(converter, 'perspective', 'thinlens', 'orthographic')
    return sensor


def _border(render, crop=True):
    render.use_border = True
    render.use_crop_to_border = crop
    render.border_min_x, render.border_max_x = 0.125, 0.75
    render.border_min_y, render.border_max_y = 0.25, 0.875


@pytest.mark.parametrize('crop', [True, False])
def test_direct_crop_and_resources(hsr_cuda_scene, tmp_path, monkeypatch, crop):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    _border(scene.render, crop)
    # Force the Blender float32 product 0.7f * 100. A double floors to 69.
    scene.render.resolution_x, scene.render.resolution_y = 200, 160
    scene.render.resolution_percentage = 50
    scene.render.border_max_x = 0.7
    converter = _export(exporter, tmp_path / 'resources')
    film = _sensor(converter)['film']
    assert (film['width'], film['height']) == (100, 80)
    assert (film['crop_offset_x'], film['crop_offset_y']) == (12, 10)
    assert (film['crop_width'], film['crop_height']) == (58, 50)
    assert film.get('pad_crop', False) == (not crop)
    monkeypatch.chdir(tmp_path)
    loaded = mi.load_dict(converter.scene_dict())
    assert len(loaded.shapes()) > 0 and len(loaded.emitters()) > 0
    image = np.asarray(mi.render(loaded, spp=2, seed=19))
    assert image.shape == ((50, 58, 3) if crop else (80, 100, 3))
    if not crop:
        mask = np.ones((80, 100), bool)
        mask[10:60, 12:70] = False
        assert not image[mask].any()
        image = image[~mask]
    assert image.max() > 0 and np.isfinite(image).all()


@pytest.mark.parametrize('projection', ['perspective', 'thinlens', 'orthographic'])
@pytest.mark.parametrize('fit,aspect', [('AUTO', (1, 2)), ('VERTICAL', (1.5, 1)),
                                        ('HORIZONTAL', (1, 1))])
def test_shift_matches_blender_projection(hsr_cuda_scene, tmp_path, projection,
                                          fit, aspect):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    render = scene.render
    _border(render)
    render.pixel_aspect_x, render.pixel_aspect_y = aspect
    camera = scene.camera
    data = camera.data
    data.type = 'ORTHO' if projection == 'orthographic' else 'PERSP'
    data.dof.use_dof = projection == 'thinlens'
    data.dof.focus_distance = 4
    data.sensor_fit = fit
    data.shift_x, data.shift_y = 0.123, -0.077
    camera.rotation_euler = (0.2, -0.13, 0.3)
    converter = _export(exporter, tmp_path)
    params = _sensor(converter)
    assert params['type'] == projection
    sensor = mi.load_dict(params)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    inverse = camera.calc_matrix_camera(depsgraph, x=64, y=48,
                                        scale_x=aspect[0], scale_y=aspect[1]).inverted()
    for u, v in ((0, 0), (0.5, 0.5), (0.9, 0.75)):
        ray, _ = sensor.sample_ray(0, 0, (u, v), (0.5, 0.5))
        # Inverse-project two depths through the full Blender lens.
        x = 2 * (8 + u * 40) / 64 - 1
        y = 1 - 2 * (6 + v * 30) / 48

        def at_depth(z):
            p = inverse @ Vector((x, y, z, 1))
            return camera.matrix_world @ (p.xyz / p.w)

        near = at_depth(-1)
        direction = (at_depth(0) - near).normalized()
        np.testing.assert_allclose(np.array(ray.o).reshape(3), near, atol=3e-5)
        np.testing.assert_allclose(np.array(ray.d).reshape(3), direction, atol=3e-5)


@pytest.mark.parametrize('orthographic', [False, True])
def test_aperture_shape(hsr_cuda_scene, tmp_path, orthographic):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    data = scene.camera.data
    data.type = 'ORTHO' if orthographic else 'PERSP'
    data.dof.use_dof = True
    data.dof.aperture_blades = 6
    data.dof.aperture_rotation = 0.4
    data.dof.aperture_ratio = 1.25
    data.dof.aperture_fstop = 2
    data.dof.focus_object = bpy.data.objects['Cube']
    params = _sensor(_export(exporter, tmp_path))
    assert params['aperture_radius'] == pytest.approx(
        0.25 if orthographic else data.lens * 0.001 / 4)
    assert params['aperture_blades'] == 6
    assert params['aperture_rotation'] == pytest.approx(0.4)
    assert params['aperture_ratio'] == pytest.approx(1.25)
    assert params['focus_distance'] == pytest.approx(6)
    sensor = mi.load_dict(params)
    ray, _ = sensor.sample_ray(0, 0, (0.5, 0.5), (0.75, 0.125))
    origin, direction = (np.array(a).reshape(3) for a in (ray.o, ray.d))
    assert np.linalg.norm(origin[:2]) > 1e-4
    hit = origin - direction * (origin[2] / direction[2])
    np.testing.assert_allclose(hit, np.zeros(3), atol=2e-5)


@pytest.mark.parametrize('engine', ['CYCLES', 'MITSUBA'])
def test_lobe_controls_are_explicit(hsr_cuda_scene, tmp_path, engine):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    scene.render.engine = engine
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 3
    scene.cycles.sample_clamp_direct = 0.13
    if engine == 'MITSUBA':
        native = _nodes(_export(exporter, tmp_path / 'native'), 'path')[0]
        assert 'cycles_lobe_limits' not in native
        assert 'diffuse_max_depth' not in native
        assert native['max_depth'] == 4
        scene.mitsuba.use_cycles_path = True
    path, = _nodes(_export(exporter, tmp_path / 'limits'), 'path')
    assert path['cycles_lobe_limits'] is True
    assert [path[f'{p}_max_depth'] for p in ('diffuse', 'glossy', 'transmission',
                                            'transparent')] == [0, 2, 8, 3]
    assert path['max_depth'] == 8
    assert path['clamp_direct'] == pytest.approx(0.13)
    assert mi.load_dict(path) is not None
    del path['cycles_lobe_limits']
    with pytest.raises(RuntimeError):
        mi.load_dict(path)
    scene.cycles.max_bounces = 0
    plain, = _nodes(_export(exporter, tmp_path / 'nonbinding'), 'path')
    assert 'cycles_lobe_limits' not in plain
    assert 'diffuse_max_depth' not in plain


def _emission(name, color):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    emitter = tree.nodes.new('ShaderNodeEmission')
    emitter.inputs['Color'].default_value = (*color, 1)
    tree.links.new(emitter.outputs['Emission'],
                   tree.nodes.get('Material Output').inputs['Surface'])
    return material


def test_effective_materials_and_layer_reuse(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    # The startup light has a radius and contributes its own shape.
    bpy.data.objects['Light'].hide_render = True
    cube = bpy.data.objects['Cube']
    cube.data.materials.clear()
    emissive = _emission('Emitter', (1, 0, 0))
    override = bpy.data.materials.new('Override')
    layer = bpy.context.view_layer
    layer.material_override = override
    empty = _export(exporter, tmp_path / 'empty')
    assert len(cube.material_slots) == 0
    assert _nodes(empty, 'packed')[0]['bsdf']['id'] == 'mat-Override'
    cube.data.materials.append(emissive)
    cube.data.materials.append(None)
    cube.data.materials.append(emissive)
    for i, face in enumerate(cube.data.polygons):
        face.material_index = i % 3
    twin = cube.copy()
    twin.location.x += 3
    scene.collection.objects.link(twin)
    converter = _export(exporter, tmp_path / 'linked')
    assert 'mat-Emitter' not in converter.export_ctx.scene_data
    assert len(_nodes(converter, 'instance')) == 2
    group, = _nodes(converter, 'shapegroup')
    shape, = [v for v in group.values() if isinstance(v, dict)]
    assert shape['bsdf']['id'] == 'mat-Override' and 'emitter' not in shape
    assert len(converter.dict_to_scene().shapes()) == 2
    layer.material_override = emissive
    _export(exporter, tmp_path / 'emissive', converter=converter)
    assert 'mat-Override' not in converter.export_ctx.scene_data
    assert not _nodes(converter, 'shapegroup')
    shapes = _nodes(converter, 'packed')
    assert len(shapes) == 2
    assert all(shape['emitter']['type'] == 'area' for shape in shapes)
    assert [s.material for s in twin.material_slots] == [emissive, None, emissive]
    assert [p.material_index for p in cube.data.polygons] == [0, 1, 2] * 2
    assert len(converter.dict_to_scene().shapes()) == 2


def _f12(scene, file):
    import mitsuba as mi
    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    scene.render.filepath = str(file)
    settings = scene.render.image_settings
    settings.file_format = 'OPEN_EXR'
    settings.color_mode = 'RGBA'
    settings.color_depth = '32'
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    return np.array(mi.Bitmap(str(file)))


@pytest.mark.parametrize('crop', [True, False])
def test_f12_uses_the_region_once(hsr_cuda_scene, tmp_path, crop):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    scene.render.engine = 'MITSUBA'
    _border(scene.render, crop)
    scene.render.film_transparent = True
    scene.mitsuba.use_cycles_path = True
    scene.cycles.diffuse_bounces = 0
    scene.camera.data.shift_x = 0.035
    scene.camera.data.shift_y = -0.04
    bpy.context.view_layer.material_override = _emission('Red', (1, 0, 0))
    converter = _export(exporter, tmp_path / 'direct')
    assert _sensor(converter)['film']['pixel_format'] == 'rgba'
    direct = np.array(mi.render(converter.dict_to_scene()))
    f12 = _f12(scene, tmp_path / 'render.exr')
    assert f12.shape == direct.shape == ((30, 40, 4) if crop else (48, 64, 4))
    if not crop:
        outside = np.ones((48, 64), bool)
        outside[6:36, 8:48] = False
        assert not f12[outside].any()
        assert not direct[outside].any()
    assert f12[..., 3].min() == 0 and f12[..., 3].max() == 1
    np.testing.assert_allclose(f12[..., 0], f12[..., 3], atol=1e-5)
    np.testing.assert_allclose(f12[..., 1:3], 0, atol=1e-5)
    np.testing.assert_allclose(f12, direct, atol=1e-5)


def test_world_lights_the_surface_through_transparent_film(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    bpy.data.objects['Light'].hide_render = True
    scene.render.film_transparent = True
    bpy.context.view_layer.world_override = bpy.data.worlds.new('Replacement')
    world = bpy.context.view_layer.world_override
    if world.node_tree is None:
        world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0, 1, 0, 1)
    converter = _export(exporter, tmp_path / 'lit')
    assert _nodes(converter, 'path')[0]['film_transparent'] is True
    assert _nodes(converter, 'constant')
    image = np.array(mi.render(converter.dict_to_scene(), seed=4, spp=8))
    assert image.shape == (48, 64, 4)
    np.testing.assert_allclose(image[0, 0], [0, 0, 0, 0])
    assert image[24, 32, 3] == 1
    assert image[20:28, 26:38, 1].mean() > 0.05
    np.testing.assert_allclose(image[..., [0, 2]], 0, atol=1e-5)


def test_f12_view_layer_override_and_aov(hsr_cuda_scene, tmp_path):
    from test_final_render import read_exr_channels
    _, scene = hsr_cuda_scene
    scene.render.engine = 'MITSUBA'
    scene.mitsuba.active_integrator = 'aov'
    scene.mitsuba.available_integrators.aov.depth = True
    scene.mitsuba.available_integrators.aov.uv = True
    scene.mitsuba.use_cycles_path = True
    scene.render.film_transparent = True
    first = bpy.context.view_layer
    first.material_override = _emission('Red', (1, 0, 0))
    second = scene.view_layers.new('Alternative')
    second.material_override = _emission('Green', (0, 1, 0))
    _border(scene.render, False)
    settings = scene.render.image_settings
    if hasattr(settings, 'media_type'):
        settings.media_type = 'MULTI_LAYER_IMAGE'
    else:
        settings.file_format = 'OPEN_EXR_MULTILAYER'
    scene.render.filepath = str(tmp_path / 'layers.exr')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    channels = read_exr_channels(scene.render.filepath)
    for layer, color, dark in ((first, 'R', 'G'), (second, 'G', 'R')):
        bright = channels[f'{layer.name}.Combined.{color}']
        assert bright.shape == (48, 64)
        assert bright[24, 32] == pytest.approx(1)
        assert channels[f'{layer.name}.Combined.{dark}'].max() == 0
        assert channels[f'{layer.name}.Combined.A'][0, 0] == 0
        depth, = [v for k, v in channels.items() if k.startswith(f'{layer.name}.depth.')]
        assert depth[24, 32] > 0 and depth[0, 0] == 0
        assert len([k for k in channels if k.startswith(f'{layer.name}.uv.')]) == 3
