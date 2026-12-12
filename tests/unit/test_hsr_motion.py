"""Shutter samples must survive source, XML and Blender render callbacks."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _border, _emission, _export, _f12, _nodes, _sensor


def _moving_scene(scene, zoom=False):
    render = scene.render
    render.use_motion_blur = True
    render.motion_blur_shutter = 1
    render.fps, render.fps_base = 30, 1.001
    bpy.context.view_layer.use_motion_blur = True
    cube = bpy.data.objects['Cube']
    for frame in range(4):
        cube.location.x = 2 * frame - 2
        cube.keyframe_insert('location', frame=frame)
        scene.camera.location.y = frame * 0.2
        scene.camera.keyframe_insert('location', frame=frame)
        if zoom:
            scene.camera.data.lens = 35 + 5 * frame
            scene.camera.data.keyframe_insert('lens', frame=frame)
    scene.frame_set(1, subframe=0.25)
    return cube


@pytest.mark.parametrize('position,offset', [('START', 0), ('CENTER', -0.5),
                                             ('END', -1)])
def test_shutter_poses(hsr_cuda_scene, tmp_path, position, offset):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    cube = _moving_scene(scene, zoom=True)
    scene.render.motion_blur_position = position
    cube.cycles.motion_steps = scene.camera.cycles.motion_steps = 2
    expected = []
    for f in (0, 0.25, 0.5, 0.75, 1):
        t = 1.25 + offset + f
        scene.frame_set(int(t), subframe=t % 1)
        expected.append((cube.matrix_world.translation.x,
                         scene.camera.matrix_world.translation.y,
                         scene.camera.data.lens))
    scene.frame_set(1, subframe=0.25)
    before = cube.matrix_world.copy()
    converter = _export(exporter, tmp_path)
    assert (scene.frame_current, scene.frame_subframe) == (1, 0.25)
    assert cube.matrix_world == before
    sensor = _sensor(converter)
    interval = scene.render.fps_base / scene.render.fps
    assert sensor['shutter_open'] == pytest.approx(offset * interval)
    assert sensor['shutter_close'] == pytest.approx((offset + 1) * interval)
    assert sensor['projection_scale_open'] == pytest.approx(
        expected[2][2] / expected[0][2])
    assert sensor['projection_scale_close'] == pytest.approx(
        expected[2][2] / expected[-1][2])
    instance, = _nodes(converter, 'instance')
    assert isinstance(sensor['to_world'], mi.AnimatedTransform4f)
    assert isinstance(instance['to_world'], mi.AnimatedTransform4f)
    for i, (x, y, _) in enumerate(expected):
        seconds = (offset + i / 4) * interval
        assert instance['to_world'].eval_scalar(seconds).translation().x == pytest.approx(x, abs=1e-5)
        assert sensor['to_world'].eval_scalar(seconds).translation().y == pytest.approx(y, abs=1e-5)
    loaded = converter.dict_to_scene()
    assert loaded.sensors()[0].world_transform_anim() is not None


def test_shutter_curve_and_rolling_rows(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    _moving_scene(scene)
    _border(scene.render)
    scene.render.motion_blur_position = 'START'
    scene.cycles.rolling_shutter_type = 'TOP'
    scene.cycles.rolling_shutter_duration = 0.3
    mapping = scene.render.motion_blur_shutter_curve
    mapping.initialize()
    points = mapping.curves[0].points
    # Factory startup files can include intermediate points. Define the
    # entire linear exposure ramp before testing its inverse CDF.
    while len(points) > 2:
        points.remove(points[1])
    points[0].location = (0, 0)
    points[1].location = (1, 1)
    for point in points:
        point.handle_type = 'VECTOR'
    mapping.update()
    for x in (0, 0.25, 0.5, 0.75, 1):
        assert mapping.evaluate(mapping.curves[0], x) == pytest.approx(x, abs=1e-4)
    params = _sensor(_export(exporter, tmp_path))
    assert params['rolling_shutter_discrete'] is True
    table = np.fromstring(params['shutter_table'], sep=',')
    assert table.shape == (256,) and np.all(np.diff(table) > 0)
    # The continuous CDF of the ramp is x^2. The discretization and
    # Cycles' first-bin fallback introduce an error of a few bins.
    assert table[128] == pytest.approx(np.sqrt(0.5), abs=0.01)
    sensor = mi.load_dict(params)
    dt = scene.render.fps_base / scene.render.fps
    for y in (0.05, 0.75):
        ray, _ = sensor.sample_ray(0.5 * dt, 0, (0.5, y), (0.5, 0.5))
        row = (6 + int(y * 30) + 1) / 48
        expected = 0.7 * row + 0.3 * np.mean(table[127:129])
        assert np.array(ray.time).item() == pytest.approx(dt * expected, abs=1e-6)


def test_disabled_motion_freezes_only_that_object(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    cube = _moving_scene(scene)
    cube.cycles.use_motion_blur = False
    converter = _export(exporter, tmp_path / 'object')
    assert not _nodes(converter, 'instance')
    assert isinstance(_sensor(converter)['to_world'], mi.AnimatedTransform4f)
    bpy.context.view_layer.use_motion_blur = False
    converter = _export(exporter, tmp_path / 'layer')
    assert 'shutter_open' not in _sensor(converter)
    assert not isinstance(_sensor(converter)['to_world'], mi.AnimatedTransform4f)


@pytest.mark.parametrize('case', ['emitter', 'deformation', 'camera'])
def test_unrepresentable_motion_restores_frame(hsr_cuda_scene, tmp_path, case):
    exporter, scene = hsr_cuda_scene
    cube = _moving_scene(scene)
    scene.render.motion_blur_position = 'END'
    if case == 'emitter':
        bpy.context.view_layer.material_override = _emission('Moving', (0, 1, 0))
    elif case == 'camera':
        for frame in (0, 2):
            scene.camera.data.shift_x = 0.1 * frame
            scene.camera.data.keyframe_insert('shift_x', frame=frame)
    else:
        cube.shape_key_add(name='Basis')
        deform = cube.shape_key_add(name='Bend')
        deform.data[0].co.x += 0.5
        for frame in (0, 2):
            deform.value = frame * 0.5
            deform.keyframe_insert('value', frame=frame)
    scene.frame_set(1, subframe=0.25)
    before = cube.matrix_world.copy()
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path, converter=converter)
    assert error.value.key == 'motion_blur_dropped'
    assert (scene.frame_current, scene.frame_subframe) == (1, 0.25)
    assert cube.matrix_world == before
    assert converter.export_ctx.packed_file is None
    assert converter.export_ctx.motion is converter.export_ctx.material_override is None


def test_motion_xml_and_direct(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    _moving_scene(scene)
    scene.view_settings.view_transform = 'Standard'
    converter = _export(exporter, tmp_path)
    filename = tmp_path / 'motion.xml'
    converter.dict_to_xml(str(filename))
    assert filename.read_text().count('<animation') == 2
    loaded = mi.load_file(str(filename))
    assert loaded.sensors()[0].world_transform_anim() is not None
    a = np.array(mi.render(converter.dict_to_scene(), seed=81, spp=4))
    b = np.array(mi.render(loaded, seed=81, spp=4))
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=2e-5)


def test_f12_motion_blur_is_visible(hsr_cuda_scene, tmp_path):
    _, scene = hsr_cuda_scene
    _moving_scene(scene)
    scene.frame_set(1)
    scene.render.engine = 'MITSUBA'
    scene.render.film_transparent = True
    scene.camera.data.mitsuba.samplers.independent.sample_count = 16
    moving = _f12(scene, tmp_path / 'moving.exr')
    assert (scene.frame_current, scene.frame_subframe) == (1, 0)
    scene.render.use_motion_blur = False
    still = _f12(scene, tmp_path / 'still.exr')

    def partial_coverage(image):
        return np.count_nonzero((image[..., 3] > 0) & (image[..., 3] < 1))

    assert partial_coverage(moving) > partial_coverage(still) + 100
    assert np.abs(moving[..., 3] - still[..., 3]).mean() > 0.05
