'''Blender camera to Mitsuba sensor conversion.

The geometric mappings (field of view, lens shift, orthographic scale,
depth of field) live in this module; the importer in
convert.importer.camera applies their inverses.
'''

import math
import os

from mathutils import Matrix

from .. import filmic
from .region import RenderRegion


###################
##   Geometry    ##
###################

def fit_dimension(sensor_fit, res_x, res_y):
    '''The resolution of the axis that Blender's sensor fit locks. Lens
    shift values are expressed relative to this dimension.'''
    if sensor_fit == 'HORIZONTAL':
        return res_x
    if sensor_fit == 'VERTICAL':
        return res_y
    return max(res_x, res_y)


def shift_to_principal_point(shift_x, shift_y, sensor_fit, res_x, res_y):
    '''Blender lens shift to Mitsuba principal point offset. Mitsuba
    expresses the offset in fractions of the film width/height with the
    y axis pointing down.'''
    fit = fit_dimension(sensor_fit, res_x, res_y)
    return shift_x * fit / res_x, -shift_y * fit / res_y


def principal_point_to_shift(offset_x, offset_y, res_x, res_y):
    '''Inverse of shift_to_principal_point for an AUTO-fit camera.'''
    fit = max(res_x, res_y)
    return offset_x * res_x / fit, -offset_y * res_y / fit


def window_projection(data, render, film):
    """Cycles camera_to_ndc parameters for the full, uncropped image."""
    if data.type not in ('PERSP', 'ORTHO'):
        return None
    x = film['width'] * render.pixel_aspect_x
    y = film['height'] * render.pixel_aspect_y
    fit = fit_dimension(data.sensor_fit, x, y)
    if data.type == 'PERSP':
        # AUTO always uses sensor width, even for a portrait render.
        span = (data.sensor_height if data.sensor_fit == 'VERTICAL'
                else data.sensor_width) / data.lens
    else:
        span = data.ortho_scale
    return {
        'perspective': data.type == 'PERSP',
        'scale_x': fit / (x * span), 'scale_y': fit / (y * span),
        'center_x': .5 - data.shift_x * fit / x,
        'center_y': .5 - data.shift_y * fit / y,
    }


def fstop_to_aperture_radius(fstop, lens):
    '''Blender f-stop and focal length (mm) to an aperture radius in
    scene units, following the Cycles thin lens model.'''
    return lens / (2.0 * fstop) / 1000.0


def aperture_radius_to_fstop(radius, lens):
    return lens / (2.0 * radius) / 1000.0


def ortho_scale_to_extent(ortho_scale, sensor_fit, res_x, res_y):
    '''Blender orthographic scale to the half extent of the Mitsuba
    orthographic sensor along its x axis.'''
    horizontal = res_x >= res_y if sensor_fit == 'AUTO' \
        else sensor_fit == 'HORIZONTAL'
    if horizontal:
        return ortho_scale / 2.0
    return ortho_scale * res_x / (2.0 * res_y)


def extent_to_ortho_scale(extent, res_x, res_y):
    '''Inverse of ortho_scale_to_extent for an AUTO-fit camera.'''
    if res_x >= res_y:
        return 2.0 * extent
    return 2.0 * extent * res_y / res_x


def focus_distance(b_camera_data, matrix_world):
    '''The focus distance in scene units, resolving a focus object to its
    distance along the view axis like Cycles does.'''
    focus_object = b_camera_data.dof.focus_object
    if focus_object is None:
        return b_camera_data.dof.focus_distance
    target = focus_object.matrix_world
    subtarget = b_camera_data.dof.focus_subtarget
    if subtarget and focus_object.pose:
        bone = focus_object.pose.bones.get(subtarget)
        if bone is not None:
            target = target @ bone.matrix
    local = matrix_world.inverted() @ target.translation
    return abs(local.z)


######################
##   Converters     ##
######################

def _fov_params(b_camera_data, res_x, res_y):
    sensor_fit = b_camera_data.sensor_fit
    if sensor_fit == 'VERTICAL':
        return {'fov_axis': 'y', 'fov': math.degrees(b_camera_data.angle_y)}
    # With AUTO fit the sensor width applies to the larger image dimension,
    # so angle_x is the field of view of the fit axis in both orientations.
    axis = 'y' if sensor_fit == 'AUTO' and res_x < res_y else 'x'
    return {'fov_axis': axis, 'fov': math.degrees(b_camera_data.angle_x)}


def camera_transform(data, matrix_world, res_x, res_y):
    """Convert a static pose or one key of an animated camera."""
    loc, rot, _ = matrix_world.decompose()
    pose = Matrix.LocRotScale(loc, rot, None)
    init_rot = Matrix.Rotation(math.pi, 4, 'Y')
    if data.type != 'ORTHO':
        return pose @ init_rot
    # In orthographic projection a lens shift translates the film plane.
    shift = Matrix.Translation((data.shift_x * data.ortho_scale,
                                data.shift_y * data.ortho_scale, 0.0))
    extent = ortho_scale_to_extent(data.ortho_scale, data.sensor_fit,
                                   res_x, res_y)
    scale = Matrix.Diagonal((extent, extent, 1.0, 1.0))
    return pose @ shift @ init_rot @ scale


def _aperture(data, matrix_world):
    dof = data.dof
    fstop = max(dof.aperture_fstop, 1.e-5)
    radius = 1.0 / (2.0 * fstop) if data.type == 'ORTHO' else \
        fstop_to_aperture_radius(fstop, data.lens)
    loc, rot, _ = matrix_world.decompose()
    distance = focus_distance(data, Matrix.LocRotScale(loc, rot, None))
    if distance <= 0:
        raise ValueError(f'Camera "{data.name}" has zero axial focus distance.')
    params = {'aperture_radius': radius, 'focus_distance': distance}
    if dof.aperture_blades >= 3:
        params.update(aperture_blades=dof.aperture_blades,
                      aperture_rotation=dof.aperture_rotation)
    if dof.aperture_ratio != 1:
        params['aperture_ratio'] = dof.aperture_ratio
    return params


# These identifiers are shared by Blender's RNA, the panorama sensor,
# the import path and the motion signature. Only read the current lens.
_PHYSICAL_SENSOR = ('sensor_width', 'sensor_height', 'sensor_fit')
PANORAMA_FIELDS = {
    'EQUIRECTANGULAR': ('longitude_min', 'longitude_max',
                        'latitude_min', 'latitude_max'),
    'CENTRAL_CYLINDRICAL': ('central_cylindrical_range_u_min',
                            'central_cylindrical_range_u_max',
                            'central_cylindrical_range_v_min',
                            'central_cylindrical_range_v_max',
                            'central_cylindrical_radius'),
    'EQUIANGULAR_CUBEMAP_FACE': (),
    'MIRRORBALL': (),
    'FISHEYE_EQUIDISTANT': ('fisheye_fov',),
    'FISHEYE_EQUISOLID': ('fisheye_fov', 'fisheye_lens', *_PHYSICAL_SENSOR),
    'FISHEYE_LENS_POLYNOMIAL': ('fisheye_fov', *_PHYSICAL_SENSOR,
                                *(f'fisheye_polynomial_k{i}' for i in range(5))),
}


def panorama_signature(data):
    """Fields that can change the projection over the exposure."""
    projection = getattr(data, 'panorama_type', None)
    fields = PANORAMA_FIELDS.get(projection, ())
    # The aperture radius depends on the ordinary focal length in mm.
    lens = data.lens if data.dof.use_dof else None
    return projection, lens, tuple(getattr(data, field) for field in fields)


def _panorama_params(data):
    """Use Cycles' normalized full-frame shifts and native radian angles."""
    projection = getattr(data, 'panorama_type', None)
    if projection not in PANORAMA_FIELDS:
        raise ValueError(f'Unknown panorama type "{projection}".')
    params = {key: getattr(data, key) for key in PANORAMA_FIELDS[projection]}
    if 'sensor_fit' in params:
        params['sensor_fit'] = params['sensor_fit'].lower()
    if any(not math.isfinite(v) for v in params.values() if isinstance(v, float)):
        raise ValueError('Panorama settings must be finite.')

    # Blender permits extra longitude revolutions and FOV values past the
    # UI slider via Python. They do not have a single camera inverse.
    if projection == 'EQUIRECTANGULAR':
        dx = data.longitude_max - data.longitude_min
        dy = data.latitude_max - data.latitude_min
    elif projection == 'CENTRAL_CYLINDRICAL':
        dx = data.central_cylindrical_range_u_max - data.central_cylindrical_range_u_min
        dy = data.central_cylindrical_range_v_max - data.central_cylindrical_range_v_min
    else:
        dx = dy = 1
    if not dx or not dy or abs(dx) > math.tau + 1e-6:
        raise ValueError('Panorama ranges must be nonempty and span at most one revolution.')
    if 'fisheye_fov' in params and not 0 < data.fisheye_fov <= math.tau + 1e-6:
        raise ValueError('Fisheye field of view must be in (0, 2*pi] radians.')

    return {'type': 'panorama', 'projection': projection.lower(),
            'shift_x': data.shift_x, 'shift_y': data.shift_y, **params}


def _uses_particle_tracing(integrator):
    """Look through wrappers such as AOV or Stokes integrators."""
    if integrator.get('type') == 'ptracer':
        return True
    return any(_uses_particle_tracing(child) for child in integrator.values()
               if isinstance(child, dict))


def convert_camera(export_ctx, b_camera, b_scene, matrix_world=None):
    """Convert a Blender camera object into a Mitsuba sensor dict."""
    if matrix_world is None:
        matrix_world = b_camera.matrix_world
    render = b_scene.render
    region = RenderRegion.from_render(render)
    # Crop never enters the projection. Mitsuba adjusts its film samples
    # relative to the full frame, including the principal point offset.
    res_x = region.width * render.pixel_aspect_x
    res_y = region.height * render.pixel_aspect_y
    data = b_camera.data
    params = None
    if data.type == 'ORTHO':
        params = {'type': 'orthographic'}
    elif data.type == 'PANO':
        try:
            params = _panorama_params(data)
        except ValueError as exc:
            export_ctx.scene_loss('camera_panorama',
                f'Camera "{b_camera.name_full}". {exc} Using a perspective camera.')
    elif data.type != 'PERSP':
        export_ctx.scene_loss('camera_type',
            f'Camera "{b_camera.name_full}" of type "{data.type}" is '
            'not supported. Exporting it as a perspective camera.')
    if params is None:
        params = _fov_params(data, res_x, res_y)
        params['type'] = 'thinlens' if data.dof.use_dof else 'perspective'
        params['principal_point_offset_x'], params['principal_point_offset_y'] = \
            shift_to_principal_point(data.shift_x, data.shift_y, data.sensor_fit,
                                     res_x, res_y)
    if data.dof.use_dof:
        if (params['type'] == 'panorama' and
                _uses_particle_tracing(getattr(export_ctx, 'medium_integrator', {}))):
            export_ctx.scene_loss('camera_panorama',
                f'Particle tracing requires a pinhole panorama for "{b_camera.name_full}". '
                'Disabling depth of field for this sensor.')
        else:
            params.update(_aperture(data, matrix_world))
    if render.pixel_aspect_x != render.pixel_aspect_y:
        params['pixel_aspect_ratio'] = render.pixel_aspect_x / render.pixel_aspect_y
    params['to_world'] = export_ctx.transform_matrix(
        camera_transform(data, matrix_world, res_x, res_y))
    params['near_clip'] = data.clip_start
    params['far_clip'] = data.clip_end
    params['sampler'] = _convert_sampler(b_camera, b_scene)
    params['film'] = _convert_film(export_ctx, b_camera, b_scene, region)
    return params


def _convert_sampler(b_camera, b_scene):
    if b_scene.render.engine == 'MITSUBA':
        return b_camera.data.mitsuba.sampler_to_dict()
    # scene.cycles only exists while the Cycles addon is enabled
    cycles = getattr(b_scene, 'cycles', None)
    return {
        'type': 'independent',
        'sample_count': cycles.samples if cycles else 64,
    }


def _convert_film(export_ctx, b_camera, b_scene, region):
    # F12 writes the cropped tile. Blender's render pipeline pads it when
    # necessary. HSR direct renders and exported XML have no such pipeline.
    pad = not export_ctx.blender_result and not b_scene.render.use_crop_to_border
    film = {'type': 'hdrfilm', **region.film_settings(pad)}
    if export_ctx.transparent_film:
        film['pixel_format'] = 'rgba'
    if export_ctx.bake_display_transform:
        film['postprocess'] = {'type': 'filmic',
                               **convert_view_settings(export_ctx, b_scene)}
    if b_scene.render.engine == 'MITSUBA':
        film['rfilter'] = b_camera.data.mitsuba.rfilter_to_dict()
    elif b_scene.render.engine == 'CYCLES':
        film['rfilter'] = _convert_pixel_filter(b_scene.cycles)
    return film


def _convert_pixel_filter(cycles):
    '''Mitsuba reconstruction filter matching Cycles' pixel filter.

    Cycles' Gaussian of width w is exp(-8 v^2 / w^2), a normal distribution
    with standard deviation w / 4. Its Blackman-Harris window spans [-w, w]
    and has a standard deviation of 0.277 w. Use the exact filter when
    installed, or the upstream Gaussian approximation on stock builds.
    '''
    width = cycles.filter_width
    if cycles.pixel_filter_type == 'BOX':
        return {'type': 'box'}
    if cycles.pixel_filter_type == 'GAUSSIAN':
        return {'type': 'gaussian', 'stddev': width / 4}
    if cycles.pixel_filter_type != 'BLACKMAN_HARRIS':
        raise NotImplementedError(f'Unknown Cycles pixel filter {cycles.pixel_filter_type!r}')
    import mitsuba as mi
    if mi.PluginManager.instance().plugin_type('blackman_harris') == mi.ObjectType.ReconstructionFilter:
        return {'type': 'blackman_harris', 'radius': width}
    return {'type': 'gaussian', 'stddev': 0.277 * width}


#######################
##   View settings   ##
#######################

def convert_view_settings(export_ctx, b_scene):
    '''The scene's color management settings as parameters of the filmic
    post-processing plugin. A view-level curve mapping is written as a table
    into the luts subfolder of the export directory and referenced by
    relative path. Views other than Filmic and Standard fall back to
    Standard.'''
    vs = b_scene.view_settings
    view = vs.view_transform
    if view not in ('Filmic', 'Standard'):
        export_ctx.log(f'The "{view}" view transform is not supported by the '
                       'filmic plugin. Falling back to "Standard".', 'WARN')
        view = 'Standard'

    look = vs.look
    if look.startswith('Filmic - '):
        look = look[len('Filmic - '):]
    if look != 'None' and look not in filmic.LOOK_CONTRAST:
        export_ctx.log(f'The "{vs.look}" look is not supported by the filmic '
                       'plugin. Ignoring it.', 'WARN')
        look = 'None'

    display = b_scene.display_settings.display_device
    if display != 'sRGB':
        export_ctx.log(f'The "{display}" display device is not supported by '
                       'the filmic plugin, which assumes sRGB.', 'WARN')
    if getattr(vs, 'use_white_balance', False):
        export_ctx.log('White balance is not supported by the filmic plugin. '
                       'Ignoring it.', 'WARN')

    params = {
        'view_transform': view,
        'exposure': vs.exposure,
        'gamma': vs.gamma,
    }
    if view == 'Filmic' and look != 'None':
        params['contrast'] = filmic.LOOK_CONTRAST[look]
    if vs.use_curve_mapping:
        if vs.curve_mapping.tone != 'STANDARD':
            export_ctx.log(f'The "{vs.curve_mapping.tone}" curve tone mode is not '
                           'supported by the filmic plugin. Using the standard mode.', 'WARN')
        folder = os.path.join(export_ctx.directory, export_ctx.LUTS_FOLDER)
        os.makedirs(folder, exist_ok=True)
        params['view_curves'] = filmic.export_view_curves(folder, vs.curve_mapping,
                                                          export_ctx.LUTS_FOLDER + '/')
    return params


def export_camera(export_ctx, camera_instance, b_scene):
    '''Convert a depsgraph camera instance and add it to the scene dict.
    Strict scene exports must never silently load a default camera.'''
    b_camera = camera_instance.object
    try:
        params = convert_camera(export_ctx, b_camera, b_scene,
                                camera_instance.matrix_world.copy())
        if export_ctx.motion is not None:
            params.update(export_ctx.motion.camera_settings(camera_instance))
            film = params['film']
            x = film['width'] * b_scene.render.pixel_aspect_x
            y = film['height'] * b_scene.render.pixel_aspect_y
            animation = export_ctx.motion.transform(
                export_ctx, camera_instance,
                lambda m: camera_transform(b_camera.data, m, x, y))
            if animation is not None:
                params['to_world'] = animation
    except Exception as e:
        if export_ctx.fail_on_scene_loss or export_ctx.blender_result:
            raise
        export_ctx.log(f'Failed to export camera "{b_camera.name_full}": '
                       f'{e}. Skipping it.', 'WARN')
        return
    if hasattr(export_ctx, 'bindings'):
        projection = window_projection(b_camera.data, b_scene.render, params['film'])
        export_ctx.bindings.record_camera(export_ctx, camera_instance, projection)
    if hasattr(export_ctx, 'medium_integrator'):
        from . import media
        media.sensor(export_ctx, params, camera_instance)
    if export_ctx.export_ids:
        export_ctx.data_add(params, name=b_camera.name_full)
    else:
        export_ctx.data_add(params)
