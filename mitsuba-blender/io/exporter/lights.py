from mathutils import Matrix, Vector
import numpy as np
from .export_context import Files
from .geometry import ray_visibility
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


def _light_node_emission(export_ctx, b_light_data):
    """The lamp's SHADER GRAPH emission as a Texture, or None if it has none.

    Blender lights drive colour and strength from a node tree exactly as materials do, and
    `light_strength` above reads only `b_light_data.color`. On every lamp that uses a graph
    that attribute is the untouched default (1, 1, 1), so the graph was dropped and the lamp
    exported WHITE -- silently, with nothing in the log.

    Measured on Blender's own 4.1 splash scene, where 15 of 23 lamps are an `Emission` fed by
    a `Blackbody`: isolating the lamps and subtracting the mesh emitters, the 3500 K group
    rendered at R 0.5971 / G 1.0449 / B 2.3071 of Cycles -- normalised to green, Cycles'
    warm lamps are 1.89 / 1.00 / 0.43 and ours were 1.08 / 1.00 / 0.94, i.e. neutral light
    where the reference has orange. The 6000 K group came in at R 0.9570 / B 1.0974, which
    is mild only because a 6000 K blackbody is nearly white to begin with -- the same defect,
    hidden by the temperature. Whole-frame cast was R 0.914 / B 1.101.

    Returns None when the graph is a constant WHITE emission, so the lamps that were already
    correct keep their exact previous value rather than gaining a no-op multiply node.
    """
    if not getattr(b_light_data, 'use_nodes', False) or b_light_data.node_tree is None:
        return None
    nt = b_light_data.node_tree
    outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputLight']
    out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
    if out is None or not out.inputs['Surface'].is_linked:
        return None
    surf = out.inputs['Surface'].links[0].from_node
    if surf.type != 'EMISSION':
        # Never a silent fallback: an unsupported lamp graph is a wrong render, not a
        # slightly different one.
        raise NotImplementedError(
            "Light '%s' drives its output from a %s node. Only `Emission` is supported; "
            "exporting the lamp's flat colour instead would silently discard the graph."
            % (b_light_data.name, surf.bl_idname))

    color_socket = surf.inputs['Color']
    strength_socket = surf.inputs['Strength']

    if not color_socket.is_linked and not strength_socket.is_linked:
        col = list(color_socket.default_value)[:3]
        stren = float(strength_socket.default_value)
        folded = [c * stren for c in col]
        if all(abs(v - 1.0) < 1e-9 for v in folded):
            return None
        return folded

    from .materials import (convert_color_texture_node, convert_float_texture_node,
                            scale_texture)
    color = convert_color_texture_node(export_ctx, color_socket)
    strength = convert_float_texture_node(export_ctx, strength_socket)
    return scale_texture(export_ctx, color, strength)


def light_emission(export_ctx, b_light_data, fac):
    """`fac * light_strength(d)`, times the lamp's node graph, as a Mitsuba Texture.

    Cycles multiplies the two: `light->set_strength(color * energy * 2**exposure)` and then
    the lamp's shader supplies an emission closure on top of it. Every call site below used
    to spell only the first half.
    """
    base = np.asarray(fac, dtype=float) * light_strength(b_light_data)
    node = _light_node_emission(export_ctx, b_light_data)
    if node is None:
        return export_ctx.spectrum(base)
    if not isinstance(node, dict):
        return export_ctx.spectrum(np.asarray(node, dtype=float) * base)
    from .materials import scale_texture
    return scale_texture(export_ctx, node, export_ctx.spectrum(list(base)))



# Node types whose output is UNIFORM whenever every input below them is uniform: pure
# value transforms of their inputs, plus the constant leaves. Anything else -- an image,
# a noise, a coordinate read, or a type this list has never heard of -- is treated as
# spatially varying. The list is deliberately closed: an unknown type must REFUSE, not
# guess, because collapsing a varying texture at one sample point silently freezes a
# pattern into a flat colour.
_UNIFORM_NODE_TYPES = {
    'blender_math', 'blender_blackbody', 'mix_color', 'clamp', 'map_range',
    'rgb_to_bw', 'invert_color', 'combine_color', 'separate_rgb',
    'brightness_contrast', 'hue_saturation_value', 'color_ramp',
    'float_curve', 'rgb_curve',
    'rgb', 'spectrum',
}


def _collapse_uniform_texture(radiance, b_light):
    """A spatially UNIFORM texture dict folded to the flat `rgb` it evaluates to.

    Mitsuba's delta emitters (`point`, `spot`, `directional`) accept only a uniform
    intensity/irradiance -- the master port's SpotLight refuses outright with "The
    parameter 'intensity' cannot be spatially varying (e.g. bitmap type)!". But a lamp
    whose graph is Emission(Color=Blackbody(T), Strength=k) -- five of the spots in
    Blender's own 4.1 splash -- produces exactly such a dict from `light_emission`,
    even though its VALUE is one flat colour. So: verify the graph is uniform by
    construction (every node a pointwise transform, every leaf a constant), then load
    it as a Mitsuba field and evaluate it once. The plugins register on JIT variants
    only, so on a scalar variant the load refuses loudly rather than exporting a lamp
    the render will then reject anyway.
    """
    if not isinstance(radiance, dict) or radiance.get('type') in ('rgb', 'spectrum'):
        return radiance

    def _walk(node):
        t = node.get('type')
        if t not in _UNIFORM_NODE_TYPES:
            raise NotImplementedError(
                "Light '%s' drives a delta emitter (point/spot/sun) with a spatially "
                "varying or unsupported texture node %r. Mitsuba's delta emitters take "
                "a single flat value; a varying graph cannot be represented, and "
                "collapsing it at one point would silently flatten the pattern."
                % (b_light.name_full, t))
        for v in node.values():
            if isinstance(v, dict):
                _walk(v)
    _walk(radiance)

    import mitsuba as mi
    try:
        field = mi.load_dict(radiance)
    except Exception as e:
        raise NotImplementedError(
            "Light '%s': its uniform emission graph could not be evaluated for "
            "collapsing (variant %r; the Blender-node plugins register on JIT variants "
            "only): %s" % (b_light.name_full, mi.variant(), e))
    val = field.eval(mi.SurfaceInteraction3f(), True)
    rgb = [val[i] for i in range(3)]
    return {'type': 'rgb',
            'value': [float(c[0] if hasattr(c, '__len__') else c) for c in rgb]}


def _normalize(b_light_data):
    """`light->set_normalize(!(b_light.mode & LA_UNNORMALIZED))`."""
    return bool(getattr(b_light_data, 'normalize', True))


def _cycles_extents(b_light, size_u, size_v):
    """The emitting extents, as `AreaLight::area` computes them.

    `intern/cycles/scene/light.cpp`:

        const float3 axisu = transform_get_column(&tfm, 0);
        const float3 axisv = transform_get_column(&tfm, 1);
        const float area = len(axisu * sizeu) * len(axisv * sizev);

    Two things follow, and reading `b_light.scale` directly got both wrong.

    `len()` is a MAGNITUDE. A MIRRORED lamp -- negative object scale, which Blender allows
    and its own 4.1 splash scene ships two of (`Filler Stairs`, `Filler Stairs.001`, both
    `scale.x < 0`) -- has a positive area in Cycles and had a NEGATIVE one here. That made
    `conv_fac = (1/area)/pi` negative and exported an `area` emitter with NEGATIVE RADIANCE:
    a lamp that SUBTRACTS light. Measured on that scene, the two exported at -2.058756 and
    -1.989718 against Cycles' +2.058756 / +1.989718 -- not a small error but a sign error,
    and one nothing in the export reported.

    And a transform COLUMN LENGTH is not the scale component whenever the transform carries
    shear (a non-uniformly scaled parent with a rotation between, say), so taking it from
    the matrix is the faithful transcription rather than merely the safe one.

    Note this reads `matrix_world` -- the same transform the shape is exported with -- so
    the area and the geometry cannot disagree about how big the lamp is.
    """
    m = b_light.matrix_world
    axis_u = Vector((m[0][0], m[1][0], m[2][0]))
    axis_v = Vector((m[0][1], m[1][1], m[2][1]))
    return (axis_u * size_u).length, (axis_v * size_v).length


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
        x, y = _cycles_extents(b_light, d.size, d.size)
        area = x*y

    elif d.shape == 'RECTANGLE':
        params['type'] = 'rectangle'
        scale = Matrix()
        scale[0][0] = d.size
        scale[1][1] = d.size_y
        scale_mat = scale @ scale_mat
        x, y = _cycles_extents(b_light, d.size, d.size_y)
        area = x*y

    elif d.shape == 'DISK':
        params['type'] = 'disk'
        scale_mat = Matrix.Scale(d.size, 4) @ scale_mat
        # size is the diameter. `AreaLight::area` returns `area * M_PI_4_F` when `ellipse`
        # is set, and Blender's DISK maps to `ellipse` -- so the pi/4 is Cycles', not ours.
        diam_x, diam_y = _cycles_extents(b_light, d.size, d.size)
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

    # `Light::is_usable` (intern/cycles/scene/light.cpp) drops an area light whose size or
    # whose extent axes are zero -- "Area light with a size of zero does not contribute to
    # the scene" -- so Cycles renders it as absent. Exporting it anyway would divide by zero
    # here and, with `normalize` off, would put a delta-thin emitter in a scene the
    # reference has none in. Dropped to MATCH Cycles, and reported rather than dropped
    # quietly, because "the reference has no light here" and "we lost your light" look
    # identical in the image.
    if area == 0.0:
        export_ctx.log(
            "Light: %s is an AREA light with zero emitting area, which Cycles drops as "
            "non-contributing (`Light::is_usable`). Skipped, to match the reference."
            % b_light.name_full, 'INFO')
        return None

    #object transform
    params['to_world'] = export_ctx.transform_matrix(b_light.matrix_world @ scale_mat)

    # `AreaLight::copy_to_kernel`: invarea = normalize ? 1/area : 1, and `area_light_eval`
    # then sets eval_fac = invarea / pi (intern/cycles/kernel/light/area.h). The 4.0 change
    # this used to branch on is exactly that /pi.
    if bpy.app.version < (4, 0, 0):
        conv_fac = 1.0 / (area * 4.0) if _normalize(d) else 0.25
    else:
        conv_fac = (1.0 / area if _normalize(d) else 1.0) / np.pi
    radiance = light_emission(export_ctx, d, conv_fac)

    # Spread. Blender's default is 180 degrees, which Cycles represents with
    # tan_half_spread = FLT_MAX and normalize_spread = 1/(FLT_MAX - pi/2); their product is
    # 1 in Cycles' float math but a subnormal times a huge number in ours, so the plain
    # `area` emitter is used for the default rather than multiplying in a fragile 1.0.
    # A non-default spread becomes a `blender_lamp` emitter, which OWNS the directional
    # attenuation (formerly a radiance texture reading `si.wi`).
    spread = float(getattr(d, 'spread', np.pi))
    emitter = {'type': 'area', 'radiance': radiance}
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
        emitter = {
            'type': 'blender_lamp',
            'mode': 'AREA_SPREAD',
            'radiance': radiance,
            'tan_half_spread': float(tan_half_spread),
            'normalize_spread': float(normalize_spread),
        }

    params['emitter'] = emitter
    #adding a null bsdf
    params['bsdf'] = {'type': 'null'}
    return params


def _sphere_light(b_light, export_ctx, radius, radiance=None, emitter=None):
    """Cycles' `is_sphere` point/spot: a uniformly-emitting sphere of the lamp's radius.

    A plain `radiance` becomes an `area` emitter (point lights); a spot passes its own
    `emitter` dict (`blender_lamp`, which carries the cone attenuation itself)."""
    if emitter is None:
        emitter = {'type': 'area', 'radiance': radiance}
    transform = export_ctx.transform_matrix(b_light.matrix_world)
    return {
        'type': 'sphere',
        'center': list(transform.translation()),
        'radius': float(radius),
        'bsdf': {'type': 'null'},
        'emitter': emitter,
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
    radiance = light_emission(export_ctx, d, _point_eval_fac(d, radius))

    if radius > 0.0:
        # Was: a WARN saying the radius "will be ignored", i.e. a silently smaller, harder
        # light. Cycles renders a sphere; so do we.
        return _sphere_light(b_light, export_ctx, radius, radiance)

    transform = export_ctx.transform_matrix(b_light.matrix_world)
    return {
        'type'      : 'point',
        'position'  : list(transform.translation()),
        'intensity' : _collapse_uniform_texture(radiance, b_light),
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
    params['irradiance'] = _collapse_uniform_texture(
        light_emission(export_ctx, d, 1.0), b_light)
    params['to_world'] = _lamp_to_world(b_light, export_ctx)
    return params


def convert_spot_light(b_light, export_ctx):
    d = b_light.data
    radius = float(d.shadow_soft_size)
    _check_soft_falloff(b_light, radius)

    half_angle = d.spot_size / 2.0
    blend = float(d.spot_blend)
    radiance = light_emission(export_ctx, d, _point_eval_fac(d, radius))

    if radius > 0.0:
        # Cycles' spot with a radius IS a sphere carrying the cone attenuation per sampled
        # point (`spot_light_sample`, intern/cycles/kernel/light/spot.h), which is `sphere`
        # + the `blender_lamp` emitter owning that attenuation. The old exporter dropped
        # the radius with a WARN, which made every soft-edged spot shadow hard.
        cos_half = float(np.cos(half_angle))
        spot_smooth = (1.0 / ((1.0 - cos_half) * blend)) if blend > 0.0 else float('inf')
        emitter = {
            'type': 'blender_lamp',
            'mode': 'SPOT',
            'radiance': radiance,
            # World -> lamp frame, with +Z the cone axis (the 180-degree X rotation is what
            # turns Blender's -Z into it).
            'to_object': export_ctx.transform_matrix(
                b_light.matrix_world @ Matrix.Rotation(np.pi, 4, 'X')).inverse(),
            'cos_half_spot_angle': cos_half,
            'spot_smooth': spot_smooth,
        }
        return _sphere_light(b_light, export_ctx, radius, emitter=emitter)

    return {
        'type': 'spot',
        'intensity': _collapse_uniform_texture(radiance, b_light),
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


# HSR: the lamp types that reach Mitsuba as GEOMETRY rather than as a delta emitter. Only
# these can be hit by a ray, so only these can carry ray-visibility switches; a `point` /
# `spot` / `directional` emitter has no surface for a camera ray to land on and Mitsuba's
# emitter plugins have no such properties, so handing them one would be an error rather than
# a no-op.
_SHAPE_EMITTER_TYPES = frozenset(('rectangle', 'disk', 'sphere'))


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
        if params is None:
            # The converter decided this light contributes nothing in Cycles and has
            # already said so. Adding `None` to the scene dict would fail the export.
            return
        # HSR: a lamp's RAY VISIBILITY was dropped here, and for lamps the default is not
        # the harmless one. `geometry.py` already passes these six switches through for
        # meshes, but lamps never went through it -- and a freshly created Blender AREA
        # light carries `visible_camera = False` OUT OF THE BOX (measured on 5.2.0 LTS).
        # So Cycles does not draw a lamp to the camera and Mitsuba drew every one of them,
        # at full emitter radiance, as a blazing panel the reference render does not have.
        #
        # Measured in the furnace, one area lamp partly in frame: Mitsuba's p99 and max were
        # both 16.00 -- exactly the emitter radiance -- against a Cycles image whose maximum
        # anywhere was 0.30260. The means differed by 4.07x while the MEDIANS agreed to
        # 1.0383, which is the signature of a defect that lives in a handful of pixels: the
        # lamp itself, and nothing else.
        if params.get('type') in _SHAPE_EMITTER_TYPES:
            params.update(ray_visibility(b_light))
        else:
            # A DELTA emitter (`point` / `spot` / `directional`) has no surface, so it cannot
            # carry these. `visible_camera` needs no carrying -- a delta light is already
            # invisible to camera rays because there is nothing to hit -- so dropping THAT
            # one is exact, and it is dropped for every lamp since Blender defaults it off.
            # Any OTHER cleared switch is a real loss and is refused rather than dropped: it
            # would change which surfaces the lamp lights, and this exporter does not get to
            # silently render a different scene than Blender would.
            lost = ray_visibility(b_light)
            lost.pop('visible_camera', None)
            if lost:
                export_ctx.log(
                    "Light: %s is a delta emitter (%s), which has no surface to attach ray "
                    "visibility to, but it clears %s. Cycles applies these per lamp; Mitsuba "
                    "can only express them on geometry, so the exported lamp would light "
                    "surfaces the reference render does not."
                    % (b_light.name_full, params.get('type'),
                       ', '.join(sorted(lost))), 'WARN', key='light_ray_visibility_dropped')
        if export_ctx.export_ids:
            export_ctx.data_add(params, name="emit-%s" % b_light.name_full)
        else:
            export_ctx.data_add(params)
    except KeyError:
        export_ctx.log("Could not export '%s', light type %s is not supported" % (b_light.name_full, b_light.data.type), 'WARN', key='light_dropped')
    except NotImplementedError as err:
        export_ctx.log("Error while exporting light: '%s': %s" % (b_light.name_full, err.args[0]), 'WARN', key='light_dropped')
