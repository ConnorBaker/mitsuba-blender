from mathutils import Matrix
import numpy as np
from .export_context import Files
import bpy

# HSR: every number below is Cycles' own, from `intern/cycles/scene/light.cpp`
# (`*::copy_to_kernel`, `*::area`) and `intern/cycles/blender/light.cpp` (`sync_light`).
# The shape of that code is: Blender's `energy` is a radiant FLUX, each light type divides
# it by its own emitting area and by pi to get a radiance (or, for a delta light, a radiant
# intensity), and `normalize` switches that division off. Reproducing the division per light
# type is what makes two engines agree on brightness; guessing it is what makes them differ
# by a constant nobody can find.


def light_strength(b_light_data):
    """Cycles' `light->set_strength(...)` (intern/cycles/blender/light.cpp):

        strength = color * energy * 2**exposure

    times the blackbody colour when `use_temperature` is on. `exposure` and `temperature`
    were both simply dropped before, so a light with either set rendered at the wrong
    brightness or the wrong colour with nothing in the log.
    """
    color = np.array(b_light_data.color[:3], dtype=float)
    if getattr(b_light_data, 'use_temperature', False):
        temp_color = getattr(b_light_data, 'temperature_color', None)
        if temp_color is None:
            raise NotImplementedError(
                "light has 'use_temperature' set, but this Blender build exposes no "
                "'temperature_color' to read it from.")
        color = color * np.array(temp_color[:3], dtype=float)
    exposure = float(getattr(b_light_data, 'exposure', 0.0))
    return color * float(b_light_data.energy) * (2.0 ** exposure)


def _normalize(b_light_data):
    """`light->set_normalize(!(b_light.mode & LA_UNNORMALIZED))`."""
    return bool(getattr(b_light_data, 'normalize', True))


def _lamp_to_world(b_light, export_ctx):
    """Blender points a lamp down its own -Z; Mitsuba's `spot` points down +Z."""
    return export_ctx.transform_matrix(b_light.matrix_world @ Matrix.Rotation(np.pi, 4, 'X'))


def convert_area_light(b_light, export_ctx):
    params = {}
    d = b_light.data

    # Mitsuba default disks and rectangles are twice as big as blender's
    scale_mat = Matrix.Scale(0.5, 4)
    # Mitsuba default disks and rectangles face up and blender's face down
    params['flip_normals'] = True

    #Compute area and scale
    if d.shape == 'SQUARE':
        params['type'] = 'rectangle'
        scale_mat = Matrix.Scale(d.size, 4) @ scale_mat
        x = d.size * b_light.scale.x
        y = d.size * b_light.scale.y
        area = x*y

    elif d.shape == 'RECTANGLE':
        params['type'] = 'rectangle'
        scale = Matrix()
        scale[0][0] = d.size
        scale[1][1] = d.size_y
        scale_mat = scale @ scale_mat
        x = d.size * b_light.scale.x
        y = d.size_y * b_light.scale.y
        area = x*y

    elif d.shape == 'DISK':
        params['type'] = 'disk'
        scale_mat = Matrix.Scale(d.size, 4) @ scale_mat
        # size is the diameter
        diam_x = d.size * b_light.scale.x
        diam_y = d.size * b_light.scale.y
        area = (np.pi * 0.25 * diam_x * diam_y)
    elif d.shape == 'ELLIPSE':
        # `AreaLight::area` multiplies by pi/4 for an ellipse exactly as for a disk, so the
        # arithmetic is the disk's; what is missing is a Mitsuba shape with two different
        # semi-axes. Refused rather than approximated by a disk, which would be a silently
        # wrong emitting area AND a silently wrong shape.
        raise NotImplementedError(
            "Light shape ELLIPSE is not supported: Mitsuba's `disk` has a single radius, "
            "so an ellipse with size != size_y has no shape to export to.")
    else:
        raise NotImplementedError("Light shape: %s is not supported." % d.shape)

    #object transform
    params['to_world'] = export_ctx.transform_matrix(b_light.matrix_world @ scale_mat)

    # `AreaLight::copy_to_kernel`: invarea = normalize ? 1/area : 1, and `area_light_eval`
    # then sets eval_fac = invarea / pi (intern/cycles/kernel/light/area.h). The 4.0 change
    # this used to branch on is exactly that /pi.
    if bpy.app.version < (4, 0, 0):
        conv_fac = 1.0 / (area * 4.0) if _normalize(d) else 0.25
    else:
        conv_fac = (1.0 / area if _normalize(d) else 1.0) / np.pi
    radiance = export_ctx.spectrum(conv_fac * light_strength(d))

    # Spread. Blender's default is 180 degrees, which Cycles represents with
    # tan_half_spread = FLT_MAX and normalize_spread = 1/(FLT_MAX - pi/2); their product is
    # 1 in Cycles' float math but a subnormal times a huge number in ours, so the wrapper is
    # omitted entirely for the default rather than multiplied in fragilely.
    spread = float(getattr(d, 'spread', np.pi))
    if abs(spread - np.pi) > 1e-6:
        half_spread = 0.5 * max(spread, 0.0)
        tan_half_spread = np.tan(half_spread)
        # `normalize_spread`, including Cycles' small-angle Taylor arm.
        if half_spread > 0.0:
            normalize_spread = (1.0 / (tan_half_spread - half_spread) if half_spread > 0.05
                                else 3.0 / half_spread ** 3)
        else:
            tan_half_spread = 0.0
            normalize_spread = 0.0
        radiance = {
            'type': 'blender_light_attenuation',
            'mode': 'AREA_SPREAD',
            'radiance': radiance,
            'tan_half_spread': float(tan_half_spread),
            'normalize_spread': float(normalize_spread),
        }

    params['emitter'] = {'type': 'area', 'radiance': radiance}
    #adding a null bsdf
    params['bsdf'] = {'type': 'null'}
    return params


def _sphere_light(b_light, export_ctx, radius, radiance):
    """Cycles' `is_sphere` point/spot: a uniformly-emitting sphere of the lamp's radius."""
    transform = export_ctx.transform_matrix(b_light.matrix_world)
    return {
        'type': 'sphere',
        'center': list(transform.translation()),
        'radius': float(radius),
        'bsdf': {'type': 'null'},
        'emitter': {'type': 'area', 'radiance': radiance},
    }


def _point_eval_fac(b_light_data, radius):
    """`PointLight::copy_to_kernel`: eval_fac = invarea / pi, with

        area    = 4*pi*r^2, or 4 when that is zero
        invarea = normalize ? 1/area : 1

    For r = 0 this is the familiar 1/(4 pi); for r > 0 it is the radiance of a sphere whose
    total emitted power is `energy`.
    """
    area = 4.0 * np.pi * radius * radius
    if area == 0.0:
        area = 4.0
    invarea = (1.0 / area) if _normalize(b_light_data) else 1.0
    return invarea / np.pi


def _check_soft_falloff(b_light, radius):
    # `point_light->set_is_sphere(!(b_light.mode & LA_USE_SOFT_FALLOFF))`. With soft falloff
    # ON and a non-zero radius Cycles switches to an ad-hoc ORIENTED DISK sampled toward the
    # shading point -- a different emitter, not a different parameter.
    if radius > 0.0 and getattr(b_light.data, 'use_soft_falloff', False):
        raise NotImplementedError(
            "'%s' has Soft Falloff enabled together with a non-zero radius (%g). Cycles "
            "then models it as an ad-hoc oriented disk rather than a sphere, which has no "
            "equivalent here." % (b_light.name_full, radius))


def convert_point_light(b_light, export_ctx):
    d = b_light.data
    radius = float(d.shadow_soft_size)
    _check_soft_falloff(b_light, radius)
    radiance = export_ctx.spectrum(_point_eval_fac(d, radius) * light_strength(d))

    if radius > 0.0:
        # Was: a WARN saying the radius "will be ignored", i.e. a silently smaller, harder
        # light. Cycles renders a sphere; so do we.
        return _sphere_light(b_light, export_ctx, radius, radiance)

    transform = export_ctx.transform_matrix(b_light.matrix_world)
    return {
        'type'      : 'point',
        'position'  : list(transform.translation()),
        'intensity' : radiance,
    }


def convert_sun_light(b_light, export_ctx):
    d = b_light.data
    angle = float(getattr(d, 'angle', 0.0))
    if angle > 0.0:
        # `SunLight::copy_to_kernel` samples a cone of half-angle `angle/2` and divides the
        # strength by the disk's solid-angle-ish area `pi*sin^2(angle/2)`. Mitsuba's
        # `directional` is a pure delta emitter with no angular extent, so this cannot be
        # expressed by scaling it -- soft shadow boundaries would be missing outright.
        raise NotImplementedError(
            "Sun '%s' has a non-zero angular diameter (%.4f rad). Mitsuba's `directional` "
            "emitter is a delta light with no angular extent, so its shadows would be hard "
            "where Cycles' are soft." % (b_light.name_full, angle))
    params = {'type': 'directional'}
    # `sun.eval_fac = normalize ? 1/area : 1`, and `SunLight::area` returns 1 when angle is
    # zero -- so at zero angle the irradiance is the strength either way.
    params['irradiance'] = export_ctx.spectrum(light_strength(d))
    params['to_world'] = _lamp_to_world(b_light, export_ctx)
    return params


def convert_spot_light(b_light, export_ctx):
    d = b_light.data
    radius = float(d.shadow_soft_size)
    _check_soft_falloff(b_light, radius)

    half_angle = d.spot_size / 2.0
    blend = float(d.spot_blend)
    radiance = _point_eval_fac(d, radius) * light_strength(d)

    if radius > 0.0:
        # Cycles' spot with a radius IS a sphere carrying the cone attenuation per sampled
        # point (`spot_light_sample`, intern/cycles/kernel/light/spot.h), which is `sphere`
        # + `area` + the attenuation texture. The old exporter dropped the radius with a
        # WARN, which made every soft-edged spot shadow hard.
        cos_half = float(np.cos(half_angle))
        spot_smooth = (1.0 / ((1.0 - cos_half) * blend)) if blend > 0.0 else float('inf')
        attenuated = {
            'type': 'blender_light_attenuation',
            'mode': 'SPOT',
            'radiance': export_ctx.spectrum(radiance),
            # World -> lamp frame, with +Z the cone axis (the 180-degree X rotation is what
            # turns Blender's -Z into it).
            'to_object': export_ctx.transform_matrix(
                b_light.matrix_world @ Matrix.Rotation(np.pi, 4, 'X')).inverse(),
            'cos_half_spot_angle': cos_half,
            'spot_smooth': spot_smooth,
        }
        return _sphere_light(b_light, export_ctx, radius, attenuated)

    return {
        'type': 'spot',
        'intensity': export_ctx.spectrum(radiance),
        # Both curves reach zero at spot_size/2; `blender_blend` then selects Cycles'
        # smoothstep-in-cosine profile instead of Mitsuba's linear-in-angle ramp, so the
        # invented `beam_width` this used to compute is gone.
        'cutoff_angle': np.degrees(half_angle),
        'blender_blend': blend,
        'to_world': _lamp_to_world(b_light, export_ctx),
    }

light_converters = {
    'AREA': convert_area_light,
    'POINT': convert_point_light,
    'SUN': convert_sun_light,
    'SPOT': convert_spot_light
}

def _is_portal(b_light_data):
    """Is this light a PORTAL rather than a light?

    Cycles' portals are not emitters at all. A portal is a hint to the sampler that says
    "the world's light arrives through this rectangle", used to importance-sample the
    background through a small opening; it contributes no radiance of its own and it
    occludes nothing. Blender's own 4.1 splash scene marks 8 of its 16 area lights this
    way -- they stand in the window openings -- so exporting them as `area` emitters
    invents eight rectangular light sources the reference render does not have.

    Mitsuba has no portal concept. Dropping them is EXACT in expectation, which is the
    thing that has to be right; what is genuinely lost is the variance reduction, so a
    scene that leaned on portals to sample a bright sun through a small window will be
    noisier here than in Cycles at equal sample counts. That is a convergence cost, not a
    bias, and it is logged rather than left for someone to discover in a residual.
    """
    cy = getattr(b_light_data, 'cycles', None)
    return bool(getattr(cy, 'is_portal', False)) if cy is not None else False


def export_light(light_instance, export_ctx):

    b_light = light_instance.object
    if _is_portal(b_light.data):
        export_ctx.log(
            "Light: %s is a Cycles PORTAL, which emits nothing -- exporting it as an "
            "emitter would add light the reference render does not have. Skipped; "
            "expect more noise where it was guiding world sampling."
            % b_light.name_full, 'INFO')
        return
    try:
        params = light_converters[b_light.data.type](b_light, export_ctx)
        if export_ctx.export_ids:
            export_ctx.data_add(params, name="emit-%s" % b_light.name_full)
        else:
            export_ctx.data_add(params)
    except KeyError:
        export_ctx.log("Could not export '%s', light type %s is not supported" % (b_light.name_full, b_light.data.type), 'WARN', key='light_dropped')
    except NotImplementedError as err:
        export_ctx.log("Error while exporting light: '%s': %s" % (b_light.name_full, err.args[0]), 'WARN', key='light_dropped')
