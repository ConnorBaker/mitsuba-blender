"""Cycles panorama geometry through direct export and scene XML."""

import math

import bpy
import numpy as np
import pytest
from mathutils import Vector
from test_camera_import import FILM, _import_sensor_xml
from test_hsr_render_features import _border, _export, _nodes

MODELS = (
    'EQUIRECTANGULAR', 'CENTRAL_CYLINDRICAL', 'EQUIANGULAR_CUBEMAP_FACE',
    'MIRRORBALL', 'FISHEYE_EQUIDISTANT', 'FISHEYE_EQUISOLID', 'FISHEYE_LENS_POLYNOMIAL',
)


def _setup(scene, model):
    data = scene.camera.data
    data.type = 'PANO'
    data.panorama_type = model
    data.shift_x, data.shift_y = 0.045, -0.023
    data.sensor_width, data.sensor_height = 30, 18
    data.clip_start, data.clip_end = 0.12, 13
    data.longitude_min, data.longitude_max = -1.65, 2.1
    data.latitude_min, data.latitude_max = -0.8, 1.1
    data.central_cylindrical_range_u_min = -2.05
    data.central_cylindrical_range_u_max = 2.05
    data.central_cylindrical_range_v_min = -0.9
    data.central_cylindrical_range_v_max = 1.4
    data.central_cylindrical_radius = 2.5
    data.fisheye_fov = 3.3
    data.fisheye_lens = 12.4
    data.fisheye_polynomial_k0 = -0.001
    data.fisheye_polynomial_k1 = -0.081
    data.fisheye_polynomial_k2 = -0.0001
    data.fisheye_polynomial_k3 = 0.000003
    data.fisheye_polynomial_k4 = -2.0e-8
    return data


def _blender_direction(data, u, v, ratio):
    """Evaluate in the Blender camera frame, with right +x, up +y and forward -z."""
    u, v = u + data.shift_x, v + data.shift_y
    x, y = u - 0.5, v - 0.5
    model = data.panorama_type
    if model == 'EQUIRECTANGULAR':
        a = (1 - u) * data.longitude_min + u * data.longitude_max
        b = (1 - v) * data.latitude_min + v * data.latitude_max
        return Vector((math.sin(a) * math.cos(b), math.sin(b), -math.cos(a) * math.cos(b)))
    if model == 'CENTRAL_CYLINDRICAL':
        a = ((1 - u) * data.central_cylindrical_range_u_min
             + u * data.central_cylindrical_range_u_max)
        b = ((1 - v) * data.central_cylindrical_range_v_min
             + v * data.central_cylindrical_range_v_max) / data.central_cylindrical_radius
        return Vector((math.sin(a), b, -math.cos(a))).normalized()
    if model == 'EQUIANGULAR_CUBEMAP_FACE':
        return Vector((math.tan(x * math.pi / 2), math.tan(y * math.pi / 2), -1)).normalized()
    if model == 'MIRRORBALL':
        normal = Vector((2 * x, 2 * y, -math.sqrt(1 - 4 * (x*x + y*y))))
        return Vector((0, 0, 1)).reflect(normal)
    if model == 'FISHEYE_EQUIDISTANT':
        theta = data.fisheye_fov * math.hypot(x, y)
    else:
        extent = data.sensor_height if data.sensor_fit == 'VERTICAL' else data.sensor_width
        horizontal = data.sensor_fit == 'HORIZONTAL' or (data.sensor_fit == 'AUTO' and ratio > 1)
        x *= extent if horizontal else extent * ratio
        y *= extent / ratio if horizontal else extent
        r = math.hypot(x, y)
        if model == 'FISHEYE_EQUISOLID':
            theta = 2 * math.asin(r / (2 * data.fisheye_lens))
        else:
            theta = -sum(getattr(data, f'fisheye_polynomial_k{i}') * r**i for i in range(5))
    phi = math.atan2(y, x)
    return Vector((math.cos(phi) * math.sin(theta), math.sin(phi) * math.sin(theta),
                   -math.cos(theta)))


def _vector(value):
    return Vector(np.array(value).reshape(3).tolist())


@pytest.mark.parametrize('projection', MODELS)
@pytest.mark.parametrize('fit,aspect', [('AUTO', (1, 2)), ('VERTICAL', (1.5, 1)),
                                        ('HORIZONTAL', (1, 1))])
def test_panorama_cropped_directions(hsr_cuda_scene, tmp_path, projection, fit, aspect):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _border(scene.render)
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = aspect
    camera = scene.camera
    camera.rotation_euler = (0.13, -0.19, 0.07)
    data = _setup(scene, projection)
    data.sensor_fit = fit
    converter = _export(exporter, tmp_path)
    params, = _nodes(converter, 'panorama')
    assert params['projection'] == projection.lower()
    assert 'fov' not in params and 'principal_point_offset_x' not in params
    sensor = mi.load_dict(params)
    ratio = 64 * aspect[0] / (48 * aspect[1])
    for u, v in ((0.34, 0.6), (0.68, 0.45), (0.80, 0.76)):
        # The region covers columns [8,48) and top-down rows [6,36).
        local = _blender_direction(data, (8 + 40 * u) / 64,
                                   1 - (6 + 30 * v) / 48, ratio)
        expected = camera.matrix_world.to_quaternion() @ local
        ray, weight = sensor.sample_ray(0, 0.5, [u, v], [0.5, 0.5])
        assert (_vector(ray.d) - expected).length < 3e-6
        actual_origin = _vector(ray.o) - data.clip_start * expected
        assert (actual_origin - camera.matrix_world.translation).length < 3e-6
        np.testing.assert_allclose(np.array(weight), 1)
        it = mi.Interaction3f()
        it.p, it.time = ray(1.0), ray.time
        ds, _ = sensor.sample_direction(it, [0.5, 0.5])
        np.testing.assert_allclose(np.array(ds.uv).reshape(2), [u * 40, v * 30],
                                   atol=5e-4)


def test_panorama_shutter_xml(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    data = _setup(scene, 'FISHEYE_LENS_POLYNOMIAL')
    data.dof.use_dof = True
    data.dof.focus_distance = 3
    data.dof.aperture_blades = 5
    data.dof.aperture_ratio = 1.2
    data.dof.aperture_rotation = 0.21
    scene.view_settings.view_transform = 'Standard'
    scene.render.use_motion_blur = True
    scene.render.motion_blur_position = 'START'
    scene.render.motion_blur_shutter = 1.0
    scene.cycles.rolling_shutter_type = 'TOP'
    scene.cycles.rolling_shutter_duration = 0.3
    bpy.context.view_layer.use_motion_blur = True
    for frame in (1, 2):
        scene.camera.location.x = frame - 1
        scene.camera.keyframe_insert('location', frame=frame)
    scene.frame_set(1)
    converter = _export(exporter, tmp_path)
    params, = _nodes(converter, 'panorama')
    assert isinstance(params['to_world'], mi.AnimatedTransform4f)
    assert params['aperture_blades'] == 5
    assert params['aperture_radius'] == pytest.approx(data.lens / (2000 * data.dof.aperture_fstop))
    assert 'projection_scale_open' not in params
    table = np.fromstring(params['shutter_table'], sep=',')
    dt = scene.render.fps_base / scene.render.fps
    expected = dt * (0.7 * (int(0.4 * 48) + 1) / 48 + 0.3 * np.mean(table[127:129]))
    filename = tmp_path / 'panorama.xml'
    converter.dict_to_xml(str(filename))
    assert 'type="panorama"' in filename.read_text()
    direct = converter.dict_to_scene()
    loaded = mi.load_file(str(filename))
    rays = []
    for sensor in (direct.sensors()[0], loaded.sensors()[0]):
        assert sensor.world_transform_anim() is not None
        ray, _ = sensor.sample_ray(0.5 * dt, 0, [0.53, 0.4], [0.24, 0.6])
        assert np.array(ray.time).item() == pytest.approx(expected, abs=1e-6)
        rays.append(np.concatenate((np.array(ray.o), np.array(ray.d))))
    np.testing.assert_allclose(*rays, atol=2e-6)
    assert scene.frame_current == 1


@pytest.mark.parametrize('model,field,end', [
    ('FISHEYE_EQUISOLID', 'fisheye_lens', 13.5),
    ('FISHEYE_LENS_POLYNOMIAL', 'fisheye_polynomial_k1', -0.085),
    ('EQUIRECTANGULAR', 'longitude_max', 2.3),
])
def test_panorama_animated_calibration_loss(hsr_cuda_scene, tmp_path, model, field, end):
    exporter, scene = hsr_cuda_scene
    data = _setup(scene, model)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_position = 'START'
    scene.render.motion_blur_shutter = 1
    bpy.context.view_layer.use_motion_blur = True
    data.keyframe_insert(field, frame=1)
    setattr(data, field, end)
    data.keyframe_insert(field, frame=2)
    scene.frame_set(1)
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path)
    assert error.value.key == 'motion_blur_dropped'
    assert scene.frame_current == 1


def test_panorama_explicit_loss(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    data = _setup(scene, 'FISHEYE_EQUIDISTANT')
    data.fisheye_fov = 3 * math.pi
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path / 'strict')
    assert error.value.key == 'camera_panorama'
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=False)
    converter = _export(exporter, tmp_path / 'warning', converter=converter)
    assert _nodes(converter, 'perspective')
    assert any('[camera_panorama]' in w for w in converter.export_ctx.warnings)


def test_panorama_import(hsr_cuda_scene, tmp_path):
    camera = _import_sensor_xml(tmp_path, f'''
        <sensor type="panorama">
            <string name="projection" value="fisheye_equisolid"/>
            <string name="sensor_fit" value="vertical"/>
            <float name="fisheye_lens" value="9.4"/>
            <float name="fisheye_fov" value="3.1"/>
            <float name="sensor_height" value="18"/>
            <float name="shift_x" value="-0.05"/>
            <float name="aperture_radius" value="0.01"/>
            <float name="focus_distance" value="2"/>
            {FILM}
        </sensor>''')
    data = camera.data
    assert data.type == 'PANO'
    assert data.panorama_type == 'FISHEYE_EQUISOLID'
    assert data.sensor_fit == 'VERTICAL'
    assert data.fisheye_lens == pytest.approx(9.4)
    assert data.fisheye_fov == pytest.approx(3.1)
    assert data.sensor_height == pytest.approx(18)
    assert data.shift_x == pytest.approx(-0.05)
    assert data.dof.use_dof
    assert data.lens / (2000 * data.dof.aperture_fstop) == pytest.approx(0.01)


def test_panorama_particle_aperture_loss(hsr_cuda_scene, tmp_path):
    """Reject a noninvertible aperture before particle tracing starts."""
    exporter, scene = hsr_cuda_scene
    data = _setup(scene, 'EQUIRECTANGULAR')
    data.dof.use_dof = True
    data.dof.focus_distance = 3
    scene.render.engine = 'MITSUBA'
    scene.mitsuba.use_cycles_path = False
    scene.mitsuba.active_integrator = 'ptracer'
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path / 'strict')
    assert error.value.key == 'camera_panorama'
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=False)
    converter = _export(exporter, tmp_path / 'warning', converter=converter)
    camera, = _nodes(converter, 'panorama')
    assert 'aperture_radius' not in camera
    assert data.dof.use_dof
    assert any('[camera_panorama]' in w for w in converter.export_ctx.warnings)
