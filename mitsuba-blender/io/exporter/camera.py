from mathutils import Matrix
import numpy as np
from math import degrees

def export_camera(camera_instance, b_scene, export_ctx):
    #camera
    b_camera = camera_instance.object#TODO: instances here too?
    params = {}

    res_x = b_scene.render.resolution_x
    res_y = b_scene.render.resolution_y

    # HSR: `type` used to be hard-coded 'perspective' and `camera.type` was never read, so an
    # ORTHO camera was exported as a PERSPECTIVE one carrying `angle_x` -- a completely
    # different projection, produced without a word of warning. A PANO camera did the same.
    cam_type = b_camera.data.type
    sensor_fit = b_camera.data.sensor_fit
    if sensor_fit == 'AUTO':
        fit_axis = 'x' if res_x >= res_y else 'y'
    elif sensor_fit == 'HORIZONTAL':
        fit_axis = 'x'
    elif sensor_fit == 'VERTICAL':
        fit_axis = 'y'
    else:
        raise NotImplementedError(
            "Unknown 'sensor_fit' value when exporting camera: %s" % sensor_fit)

    if cam_type == 'PERSP':
        params['type'] = 'perspective'
        params['fov_axis'] = fit_axis
        params['fov'] = degrees(b_camera.data.angle_x if fit_axis == 'x'
                                else b_camera.data.angle_y)
        params["principal_point_offset_x"] = b_camera.data.shift_x / res_x * max(res_x, res_y)
        params["principal_point_offset_y"] = -b_camera.data.shift_y / res_y * max(res_x, res_y)
    elif cam_type == 'ORTHO':
        params['type'] = 'orthographic'
        # Mitsuba's `orthographic` sees camera-space x in [-1, 1] and y in [-1/a, 1/a] with
        # a = width/height, so a UNIFORM scale reproduces Blender's `ortho_scale` on whichever
        # axis the sensor fit puts it: the other axis then follows the film aspect in both
        # renderers. Blender applies no shift in orthographic mode, so there is no offset.
        half = b_camera.data.ortho_scale * 0.5
        if fit_axis == 'y':
            half *= float(res_x) / float(res_y)
        params['ortho_half_extent'] = half
        if b_camera.data.shift_x != 0.0 or b_camera.data.shift_y != 0.0:
            raise NotImplementedError(
                "Orthographic camera shift is not supported by Mitsuba's `orthographic` "
                "sensor.")
    else:
        raise NotImplementedError(
            "Camera type '%s' has no Mitsuba counterpart; only 'PERSP' and 'ORTHO' are "
            "supported." % cam_type)

    #TODO: test other parameters relevance (camera.lens, orthographic_scale, dof...)
    params['near_clip'] = b_camera.data.clip_start
    params['far_clip'] = b_camera.data.clip_end
    #TODO: check that distance units are consistent everywhere (e.g. mm everywhere)
    #TODO enable focus thin lens / cam.dof

    init_rot = Matrix.Rotation(np.pi, 4, 'Y')
    world = b_camera.matrix_world @ init_rot
    if params['type'] == 'orthographic':
        # The half-extent rides in `to_world` for this sensor -- it has no `scale` property.
        world = world @ Matrix.Diagonal((params.pop('ortho_half_extent'),) * 2 + (1.0, 1.0))
    params['to_world'] = export_ctx.transform_matrix(world)

    if b_scene.render.engine == 'MITSUBA':
        sampler = getattr(b_camera.data.mitsuba.samplers, b_camera.data.mitsuba.active_sampler).to_dict()
    else:
        sampler = {'type' : 'independent'}
        sampler['sample_count'] = b_scene.cycles.samples

    params['sampler'] = sampler

    film = {}
    film['type'] = 'hdrfilm'

    scale = b_scene.render.resolution_percentage / 100
    film['width'] = int(res_x * scale)
    film['height'] = int(res_y * scale)


    if b_scene.render.engine == 'MITSUBA':
        film['rfilter'] = getattr(b_camera.data.mitsuba.rfilters, b_camera.data.mitsuba.active_rfilter).to_dict()
    elif b_scene.render.engine == 'CYCLES':
        if b_scene.cycles.pixel_filter_type == 'GAUSSIAN':
            film['rfilter'] = {
                'type': 'gaussian',
                'stddev' : b_scene.cycles.filter_width
            }
        elif b_scene.cycles.pixel_filter_type == 'BOX':
            film['rfilter'] = {'type' : 'box'}

    params['film'] = film

    if export_ctx.export_ids:
        export_ctx.data_add(params, name=b_camera.name_full)
    else:
        export_ctx.data_add(params)
