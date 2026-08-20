from mathutils import Matrix, Vector
import numpy as np
from math import degrees


def dof_focus_distance(export_ctx, b_camera, b_dof):
    """The world-space distance from the aperture to the plane in focus.

    Blender offers this either as a number or as an OBJECT to focus on, and the two are not
    interchangeable: with a focus object the number in the UI is ignored entirely, so reading
    `focus_distance` when `focus_object` is set focuses at whatever value happened to be left
    in the field. Mitsuba's `thinlens` places its focal plane at z = `focus_distance` in
    CAMERA space (`focus_p = near_p * (focus_distance / near_p.z())`, src/sensors/thinlens.cpp),
    i.e. the distance is measured along the view axis rather than to a point -- so the focus
    object's origin is projected onto that axis, which is also what Cycles does.

    A focus SUBTARGET (a bone of an armature focus object) needs the evaluated pose to
    resolve and is not read here; that is reported rather than quietly focusing on the
    armature's origin instead.
    """
    focus_object = getattr(b_dof, 'focus_object', None)
    if focus_object is None:
        return float(b_dof.focus_distance)
    if getattr(b_dof, 'focus_subtarget', ''):
        export_ctx.log(
            "Camera '%s': depth of field focuses on bone '%s' of '%s'. Only the focus "
            "OBJECT's origin is read here, so the focal plane will sit at the armature "
            "origin instead of at the bone."
            % (b_camera.name_full, b_dof.focus_subtarget, focus_object.name),
            'WARN', key='camera_dof_focus_subtarget')
    cam_mat = b_camera.matrix_world
    view_dir = (cam_mat.to_3x3() @ Vector((0.0, 0.0, -1.0)))
    if view_dir.length == 0.0:
        raise NotImplementedError(
            "Camera '%s' has a degenerate transform; its view axis cannot be normalized, so "
            "the focus object's distance is undefined." % b_camera.name_full)
    view_dir.normalize()
    delta = focus_object.matrix_world.translation - cam_mat.translation
    return abs(view_dir.dot(delta))


def export_camera(camera_instance, b_scene, export_ctx):
    #camera
    b_camera = camera_instance.object#TODO: instances here too?
    params = {}

    res_x = b_scene.render.resolution_x
    res_y = b_scene.render.resolution_y
    # HSR: Blender's PIXEL aspect ratio. `hdrfilm` has no counterpart -- its pixels are
    # square -- so a non-square aspect changes the image's shape in Blender and not here.
    # It is also an input to the sensor-fit decision below, which is why it is read even
    # though nothing downstream can carry it.
    aspect_x = float(b_scene.render.pixel_aspect_x)
    aspect_y = float(b_scene.render.pixel_aspect_y)
    if aspect_x != aspect_y:
        export_ctx.log(
            "Camera '%s': the render has a non-square pixel aspect ratio (%g : %g). "
            "Mitsuba's `hdrfilm` has square pixels, so the exported image has a different "
            "shape -- and the field of view is fitted to a different axis ratio -- than the "
            "Blender render." % (b_camera.name_full, aspect_x, aspect_y),
            'WARN', key='pixel_aspect')

    # HSR: `type` used to be hard-coded 'perspective' and `camera.type` was never read, so an
    # ORTHO camera was exported as a PERSPECTIVE one carrying `angle_x` -- a completely
    # different projection, produced without a word of warning. A PANO camera did the same.
    cam_type = b_camera.data.type
    sensor_fit = b_camera.data.sensor_fit
    if sensor_fit == 'AUTO':
        # HSR: Blender compares the two axes AFTER the pixel aspect ratio is applied
        # (`camera_sensor_fit(params->sensor_fit, xasp * winx, yasp * winy)`), so a
        # 1920x1080 render with a 2:1 pixel aspect fits VERTICALLY in Blender. Comparing the
        # bare resolutions picked the other axis and exported a different field of view,
        # with nothing to say so.
        fit_axis = 'x' if res_x * aspect_x >= res_y * aspect_y else 'y'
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

    params['near_clip'] = b_camera.data.clip_start
    params['far_clip'] = b_camera.data.clip_end

    # HSR: DEPTH OF FIELD. This used to be two TODOs and no code, so every camera exported
    # as a pinhole -- an infinite depth of field standing in for a finite one, which on a
    # shallow-DOF shot is most of the image. Mitsuba has `thinlens`, which is `perspective`
    # plus a circular aperture, so the perspective case is EXPRESSIBLE and is now exported
    # rather than reported as a loss.
    #
    # Cycles derives the aperture from the f-number the same way (`blender/camera.cpp`:
    # `aperturesize = (lens * 1e-3f) / (2.0f * fstop)`, i.e. the aperture RADIUS in metres
    # from a focal length in millimetres), and `thinlens.aperture_radius` is likewise a
    # radius in scene units.
    b_dof = getattr(b_camera.data, 'dof', None)
    if b_dof is not None and getattr(b_dof, 'use_dof', False):
        if params['type'] != 'perspective':
            # Cycles gives an orthographic camera a defocus blur too (with the aperture
            # taken as `1 / (2 * fstop)`); Mitsuba's `orthographic` has no aperture at all,
            # so there is nothing to export it onto.
            export_ctx.log(
                "Camera '%s': depth of field is enabled on a %s camera. Mitsuba's "
                "`orthographic` sensor has no aperture, so the exported image will be "
                "rendered with everything in focus."
                % (b_camera.name_full, cam_type),
                'WARN', key='camera_dof_ortho')
        else:
            if b_camera.data.shift_x != 0.0 or b_camera.data.shift_y != 0.0:
                # `thinlens` has no `principal_point_offset_*` (only `perspective` does), so
                # the two cannot both be carried. The aperture is the larger effect, so the
                # shift is what is dropped -- loudly.
                export_ctx.log(
                    "Camera '%s': the lens shift (%g, %g) cannot be exported together with "
                    "depth of field -- Mitsuba's `thinlens` sensor has no principal point "
                    "offset. The shift will be ignored."
                    % (b_camera.name_full, b_camera.data.shift_x, b_camera.data.shift_y),
                    'WARN', key='camera_dof_shift')
            params.pop('principal_point_offset_x', None)
            params.pop('principal_point_offset_y', None)

            # Cycles floors the f-number the same way rather than dividing by zero.
            fstop = max(float(b_dof.aperture_fstop), 1e-5)
            params['type'] = 'thinlens'
            params['aperture_radius'] = (float(b_camera.data.lens) * 1e-3) / (2.0 * fstop)
            params['focus_distance'] = dof_focus_distance(export_ctx, b_camera, b_dof)

            # Aperture SHAPE. `thinlens` samples a disc; Blender can sample a polygon
            # (`aperture_blades`) and stretch it (`aperture_ratio`, anamorphic bokeh). The
            # amount of blur is the same either way, so this changes the shape of every
            # out-of-focus highlight rather than the exposure -- and it is not expressible.
            blades = int(getattr(b_dof, 'aperture_blades', 0))
            ratio = float(getattr(b_dof, 'aperture_ratio', 1.0))
            if blades != 0 or ratio != 1.0:
                export_ctx.log(
                    "Camera '%s': the aperture is not a circle (blades=%d, ratio=%g), and "
                    "Mitsuba's `thinlens` samples a disc. Out-of-focus highlights will have "
                    "the wrong shape." % (b_camera.name_full, blades, ratio),
                    'WARN', key='camera_dof_bokeh')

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
        # HSR: Cycles' `filter_width` is a WIDTH in pixels and every filter scales it
        # differently before use, so it cannot be handed to Mitsuba unconverted. From
        # `intern/cycles/scene/film.cpp`, where the table builder rescales `width` per
        # filter type and then samples the filter over [0, width/2]:
        #
        #   GAUSSIAN         width *= 3;  f(v) = exp(-2 (6v/width)^2)
        #                    => with W = 3*fw this is exp(-8 v^2 / fw^2), and matching
        #                       Mitsuba's exp(-v^2 / 2 sigma^2) gives sigma = fw/4.
        #   BLACKMAN_HARRIS  width *= 2;  support is [-width/2, width/2] = [-fw, fw],
        #                    => radius = fw, passed straight through.
        #   BOX              width unchanged.
        #
        # The Gaussian branch used to pass `filter_width` as `stddev` directly, which is
        # 4x too wide: at Blender's default 1.5 that is a filter of radius 6 px standing
        # in for one of radius 1.5, i.e. a visibly blurrier image from the same samples.
        # The two supports still differ slightly -- Cycles integrates its Gaussian out to
        # 1.5*fw where Mitsuba truncates at 4*sigma = fw -- but Cycles' own filter is
        # exp(-8) = 3.4e-4 of its peak there, so the discarded tail is negligible.
        filter_type = b_scene.cycles.pixel_filter_type
        if filter_type == 'GAUSSIAN':
            film['rfilter'] = {
                'type': 'gaussian',
                'stddev': b_scene.cycles.filter_width / 4.0
            }
        elif filter_type == 'BLACKMAN_HARRIS':
            # Cycles' DEFAULT, and Mitsuba had no such filter until one was added for
            # exactly this. Before that this branch did not exist, no `rfilter` key was
            # written at all, and every default Blender scene silently reconstructed
            # through Mitsuba's own default Gaussian instead.
            film['rfilter'] = {
                'type': 'blackman_harris',
                'radius': b_scene.cycles.filter_width
            }
        elif filter_type == 'BOX':
            film['rfilter'] = {'type': 'box'}
        else:
            raise NotImplementedError(
                "Cycles pixel filter '%s' has no Mitsuba equivalent. Reconstructing with "
                "a different filter changes every pixel, so this is refused rather than "
                "substituted." % filter_type)
    else:
        raise NotImplementedError(
            "Render engine '%s' is neither CYCLES nor MITSUBA, so there is nothing to "
            "read the sampler and pixel filter from." % b_scene.render.engine)

    params['film'] = film

    if export_ctx.export_ids:
        export_ctx.data_add(params, name=b_camera.name_full)
    else:
        export_ctx.data_add(params)
