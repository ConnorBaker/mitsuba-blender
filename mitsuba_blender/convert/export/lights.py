'''Blender light to Mitsuba emitter conversion.

The radiometric conversions between Blender lights (radiant power in
watts, following the Cycles conventions) and Mitsuba emitters (radiant
intensity, irradiance or radiance) live in this module; the importer in
convert.importer.lights applies their inverses.
'''

import math
import os

import bpy
from mathutils import Matrix, Vector

from . import check_emitter_camera_visibility, ray_visibility
from .ies import parse_ies, format_table, light_direction_factor
from .. import ConversionError
from ...compat import uses_nodes


###################
##  Radiometry   ##
###################

def power_to_intensity(power):
    '''Radiant power (W) of a Blender point or spot light to radiant
    intensity (W/sr). Cycles normalizes by the full sphere regardless of
    the spot cone angle.'''
    return power / (4.0 * math.pi)


def intensity_to_power(intensity):
    return intensity * 4.0 * math.pi


def power_to_radiance(power, area):
    '''Radiant power (W) of a one-sided Lambertian area emitter to
    radiance (W/(sr*m^2)).'''
    return power / (math.pi * area)


def radiance_to_power(radiance, area):
    return radiance * math.pi * area


def sphere_area(radius):
    return 4.0 * math.pi * radius * radius


def spot_beam_width(spot_size, spot_blend):
    '''The angle at which the falloff of a Blender spot light begins,
    following the Cycles falloff curve. All angles are in radians.'''
    alpha = spot_size / 2.0
    return math.acos(spot_blend + (1.0 - spot_blend) * math.cos(alpha))


def spot_blend(spot_size, beam_width):
    '''Inverse of spot_beam_width.'''
    denom = 1.0 - math.cos(spot_size / 2.0)
    if denom < 1e-9:
        return 0.0
    blend = (math.cos(beam_width) - math.cos(spot_size / 2.0)) / denom
    return min(max(blend, 0.0), 1.0)


###########################
##   Light node trees    ##
###########################

# Value of an IES texture whose profile Cycles cannot load
# (cycles/src/kernel/util/ies.h)
IES_FALLBACK = 100.0

# Radius given to a point or spot light without one so that it can carry
# an IES profile, which only the cycles_lights shape evaluates
IES_POINT_RADIUS = 1e-3


def _ies_profile(export_ctx, b_light, node):
    '''The parsed profile of an IES texture node, or None when Cycles would
    substitute its constant. Profiles are cached on the export context.'''
    cache = export_ctx.ies_profiles
    internal = node.mode == 'INTERNAL'
    if internal:
        if node.ies is None:
            export_ctx.log(f'Light "{b_light.name_full}": its IES node has no '
                           'text block. Using the constant that Cycles '
                           'substitutes for a missing profile.', 'WARN')
            return None
        key = ('text', node.ies.name_full)
    else:
        path = bpy.path.abspath(node.filepath, library=b_light.data.library)
        key = ('file', os.path.normpath(path))
    if key in cache:
        return cache[key]
    try:
        if internal:
            source = node.ies.as_string()
        else:
            with open(path, 'rb') as f:
                source = f.read()
        profile = parse_ies(source)
    except OSError as e:
        export_ctx.log(f'Light "{b_light.name_full}": cannot read its IES '
                       f'profile "{node.filepath}" ({e.strerror}). Using the '
                       'constant that Cycles substitutes for a missing '
                       'profile.', 'WARN')
        profile = None
    except ValueError as e:
        export_ctx.log(f'Light "{b_light.name_full}": cannot parse its IES '
                       f'profile ({e}). Using the constant that Cycles '
                       'substitutes for a missing profile.', 'WARN')
        profile = None
    cache[key] = profile
    return profile


def ies_light_properties(profile):
    '''The IES entries of a cycles_lights light for a parsed profile: the
    resampled table, its column count and its angular range. Lights that
    share a profile share the result.'''
    if not hasattr(profile, 'light_properties'):
        table, bounds = profile.resample()
        profile.light_properties = {
            'table': format_table(table),
            'columns': int(table.shape[1]),
            'range': ' '.join(f'{math.degrees(a):g}' for a in bounds),
        }
    return profile.light_properties


def _gray(rgb):
    '''Cycles converts colors to floats by their luminance.'''
    if rgb[0] == rgb[1] == rgb[2]:
        # Preserve float socket values exactly, including Blackbody knots.
        return rgb[0]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _rgb(value):
    if isinstance(value, (int, float)):
        return (float(value),) * 3
    return tuple(float(v) for v in value[:3])


def _falloff_distance(export_ctx, b_light, matrix_world):
    '''Distance from the light to the first surface along its -Z axis that
    lies beyond its radius, or None if there is none.'''
    depsgraph = export_ctx.deg
    if depsgraph is None:
        return None
    origin = matrix_world.translation.copy()
    direction = (matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    radius = getattr(b_light.data, 'shadow_soft_size', 0.0)
    distance = 0.0
    for _ in range(32):
        hit, location, *_ = depsgraph.scene.ray_cast(
            depsgraph, origin + direction * (distance + 1e-4), direction)
        if not hit:
            return None
        distance = (location - origin).length
        if distance > radius:
            return distance
    return None


def _constant_falloff_input(socket):
    while socket.is_linked:
        link = socket.links[0]
        node = link.from_node
        if link.is_muted or node.mute:
            return False
        if node.bl_idname != 'NodeReroute':
            return node.bl_idname in ('ShaderNodeValue', 'ShaderNodeRGB')
        socket = node.inputs[0]
    return True


def _socket_value(export_ctx, b_light, matrix_world, socket, ies=None, falloff=None):
    '''Value of an input socket of a light node tree as an (r, g, b) tuple.
    ``ies`` is a list that receives the profile of an IES texture node
    when the light can evaluate one per direction, in which case the node
    only contributes its strength here. Without the list, or for further
    IES nodes, the node contributes the profile's value along the light
    axis. A non-None falloff list collects one distance factor from a
    top-level Emission input, possibly through a reroute.'''

    default = _rgb(getattr(socket, 'default_value', 1.0))
    if not socket.is_linked:
        return default
    link = socket.links[0]
    node, output = link.from_node, link.from_socket

    def value(name):
        return _socket_value(export_ctx, b_light, matrix_world,
                             node.inputs[name], ies)

    kind = node.bl_idname
    if link.is_muted or node.mute:
        pass
    elif kind == 'NodeReroute':
        return _socket_value(export_ctx, b_light, matrix_world,
                             node.inputs[0], ies, falloff)
    elif kind in ('ShaderNodeValue', 'ShaderNodeRGB'):
        return _rgb(output.default_value)
    elif kind == 'ShaderNodeBlackbody':
        from .blackbody import scene_linear
        return scene_linear(_gray(value('Temperature')))
    elif kind == 'ShaderNodeTexIES':
        strength = _gray(value('Strength'))
        profile = _ies_profile(export_ctx, b_light, node)
        if profile is None:
            return _rgb(strength * IES_FALLBACK)
        if ies is not None and not ies:
            ies.append(profile)
            return _rgb(strength)
        if ies:
            reason = 'only one IES profile per light is supported'
        else:
            reason = 'only point and spot lights can carry an IES profile'
        export_ctx.scene_loss('light_ies', f'Light "{b_light.name_full}": {reason}. '
                              'Using the profile along the light axis.')
        return _rgb(strength * light_direction_factor(profile, (0, 0, -1)))
    elif kind == 'ShaderNodeLightFalloff':
        strength, smooth = _gray(value('Strength')), _gray(value('Smooth'))
        # Cycles ignores the node for distant lights
        if (b_light.data.type == 'SUN' or
                (output.identifier == 'Quadratic' and smooth <= 0.0)):
            return _rgb(strength)
        exponent = {'Quadratic': 0, 'Linear': 1, 'Constant': 2}[output.identifier]
        if (falloff is not None and not falloff
                and all(_constant_falloff_input(node.inputs[key])
                        for key in ('Strength', 'Smooth'))):
            if not math.isfinite(smooth):
                raise ConversionError('nonfinite Light Falloff smoothing')
            falloff.append((exponent, max(0.0, smooth)))
            return _rgb(strength)
        distance = _falloff_distance(export_ctx, b_light, matrix_world)
        if distance is None:
            export_ctx.scene_loss('light_falloff', f'Light "{b_light.name_full}": '
                                  'no surface found along the light axis. '
                                  'Ignoring the falloff.')
            return _rgb(strength)
        # Keep the existing opt-in approximation for other emitters or
        # for graphs where the distance dependency cannot be factored out.
        export_ctx.scene_loss('light_falloff', f'Light "{b_light.name_full}": '
                              'evaluating its Light Falloff node at a '
                              f'distance of {distance:.3g}.')
        strength *= distance ** exponent
        if smooth > 0.0:
            strength *= distance * distance / (smooth + distance * distance)
        return _rgb(strength)
    elif kind == 'ShaderNodeValToRGB':
        fac = min(max(_gray(value('Fac')), 0.0), 1.0)
        color = node.color_ramp.evaluate(fac)
        return _rgb(color[3]) if output.identifier == 'Alpha' else _rgb(color)
    export_ctx.scene_loss('light_node', f'Light "{b_light.name_full}": node '
                          f'"{node.name}" is unsupported. Using the default '
                          f'value of the socket "{socket.name}" it feeds.')
    return default


def light_node_factor(export_ctx, b_light, matrix_world, ies=None, falloff=None):
    '''Color factor that the Cycles node tree of a light applies to its power,
    i.e. the color times the strength of its Emission shader. ``ies`` is
    a list that receives the profile of an IES texture node in the tree,
    see _socket_value.'''
    data = b_light.data
    tree = data.node_tree if uses_nodes(data) else None
    output = tree.get_output_node('CYCLES') if tree else None
    if output is None or not output.inputs['Surface'].is_linked:
        return (1.0, 1.0, 1.0)
    shader = output.inputs['Surface'].links[0].from_node
    if shader.bl_idname != 'ShaderNodeEmission':
        export_ctx.scene_loss('light_shader', f'Light "{b_light.name_full}": '
                              'only an Emission shader is supported in light '
                              'node trees. Ignoring the node tree.')
        return (1.0, 1.0, 1.0)
    color = _socket_value(export_ctx, b_light, matrix_world,
                          shader.inputs['Color'], ies, falloff)
    strength = _gray(_socket_value(export_ctx, b_light, matrix_world,
                                   shader.inputs['Strength'], ies, falloff))
    return tuple(c * strength for c in color)


####################
##   Converters   ##
####################

def _colored(scalar, color):
    return [scalar * c for c in color[:3]]


def _cycles_light(export_ctx, b_light, matrix_world, color, profile):
    '''One light of the addon's cycles_lights shape, which the export
    context merges into a single shape per visibility class (see
    ExportContext.add_cycles_light). Cycles samples a light with a radius
    as a disk facing the shaded point and radiates P / (4 pi^2 r^2). A
    light with an IES profile carries the resampled table and its local
    frame, in which the shape evaluates the profile.'''
    data = b_light.data
    if not getattr(data, 'use_soft_falloff', True) and data.shadow_soft_size > 0.0:
        export_ctx.scene_loss('light_sphere', f'Light "{b_light.name_full}" '
                              'needs a sphere with angular emission. '
                              'Approximating it with a facing disk.')
    radius = data.shadow_soft_size
    if radius <= 0.0:
        export_ctx.log(f'Light "{b_light.name_full}": only lights with a '
                       'radius can carry an IES profile. Exporting it with '
                       f'a radius of {IES_POINT_RADIUS:g}.', 'INFO')
        radius = IES_POINT_RADIUS
    light = {
        'type': 'cycles_lights',
        'p': list(export_ctx.transform_matrix(matrix_world).translation()),
        'r': radius,
        'power': export_ctx.spectrum(_colored(data.energy, color)),
    }
    if profile is not None:
        light['ies'] = ies_light_properties(profile)
        light['frame'] = export_ctx.transform_matrix(
            matrix_world.to_3x3().to_4x4())
    return light


def _supports_lamp():
    import mitsuba as mi
    return not mi.variant().startswith('scalar') and not mi.is_polarized


def _sphere_light(export_ctx, data, matrix_world, color):
    """Cycles uses a sphere for a bulb with Soft Falloff disabled."""
    radius = data.shadow_soft_size
    radiance = _colored(power_to_radiance(data.energy, sphere_area(radius)), color)
    lamp = {'type': 'area', 'radiance': export_ctx.spectrum(radiance)}
    transform = export_ctx.transform_matrix(matrix_world)
    if data.type == 'SPOT':
        cosine = math.cos(data.spot_size / 2.0)
        width = (1.0 - cosine) * data.spot_blend
        flip = Matrix.Rotation(math.pi, 4, 'X')
        lamp.update({
            'type': 'blender_lamp',
            'mode': 'SPOT',
            'to_object': export_ctx.transform_matrix(matrix_world @ flip).inverse(),
            'cos_half_spot_angle': cosine,
            # Keep the hard edge finite, including when written to XML.
            'spot_smooth': 1.0 / max(width, 1.e-30),
        })
        export_ctx.finite_spots.append(lamp)
    return {
        'type': 'sphere',
        'center': list(transform.translation()),
        'radius': radius,
        'bsdf': {'type': 'null'},
        'emitter': lamp,
    }


def _convert_point(export_ctx, b_light, matrix_world, color, profile=None):
    data = b_light.data
    if (data.shadow_soft_size > 0.0 and profile is None and
            not getattr(data, 'use_soft_falloff', True)):
        return _sphere_light(export_ctx, data, matrix_world, color)
    if data.shadow_soft_size > 0.0 or profile is not None:
        return _cycles_light(export_ctx, b_light, matrix_world, color,
                             profile)
    return {
        'type': 'point',
        'position': list(
            export_ctx.transform_matrix(matrix_world).translation()),
        'intensity': export_ctx.spectrum(
            _colored(power_to_intensity(data.energy), color)),
    }


def _convert_spot(export_ctx, b_light, matrix_world, color, profile=None):
    data = b_light.data
    if (data.shadow_soft_size > 0.0 and profile is None and
            not getattr(data, 'use_soft_falloff', True) and _supports_lamp()):
        return _sphere_light(export_ctx, data, matrix_world, color)
    if data.shadow_soft_size > 0.0 or profile is not None:
        light = _cycles_light(export_ctx, b_light, matrix_world, color,
                              profile)
        # Blender spot lights emit along their local -Z axis
        axis = (export_ctx.axis_mat @ matrix_world).to_3x3() \
            @ Vector((0.0, 0.0, -1.0))
        light['dir'] = list(axis.normalized())
        light['angle'] = math.degrees(data.spot_size)
        light['blend'] = data.spot_blend
        return light
    # Blender spot lights point along -Z, Mitsuba's along +Z
    flip = Matrix.Rotation(math.pi, 4, 'X')
    return {
        'type': 'spot',
        'intensity': export_ctx.spectrum(
            _colored(power_to_intensity(data.energy), color)),
        'cutoff_angle': math.degrees(data.spot_size / 2.0),
        'beam_width': math.degrees(
            spot_beam_width(data.spot_size, data.spot_blend)),
        'to_world': export_ctx.transform_matrix(matrix_world @ flip),
    }


def _convert_sun(export_ctx, b_light, matrix_world, color):
    data = b_light.data
    # Blender sun lights shine along -Z, Mitsuba's along +Z
    flip = Matrix.Rotation(math.pi, 4, 'X')
    # Mitsuba's directional emitter does not normalize the direction it
    # reads from `to_world`, so any object scale would scale the
    # irradiance. Cycles only uses the orientation of a sun light.
    orientation = (matrix_world @ flip).to_3x3().normalized().to_4x4()
    emitter = {
        'type': 'directional',
        # The energy of a Blender sun light is its irradiance in W/m^2
        'irradiance': export_ctx.spectrum(_colored(data.energy, color)),
        'to_world': export_ctx.transform_matrix(orientation),
    }
    # Both renderers sample the sun disc of the given angular diameter,
    # which softens the shadows. Mitsuba expects degrees.
    if data.angle > 0.0:
        emitter['angle'] = math.degrees(data.angle)
    return emitter


def _convert_area(export_ctx, b_light, matrix_world, color):
    data = b_light.data
    obj_scale = matrix_world.to_scale()
    sx, sy = abs(obj_scale.x), abs(obj_scale.y)
    size_x = data.size
    if data.shape in ('SQUARE', 'DISK'):
        size_y = data.size
    elif data.shape in ('RECTANGLE', 'ELLIPSE'):
        size_y = data.size_y
    else:
        raise ConversionError(f'area light shape {data.shape} is not '
                              'supported')
    if data.shape in ('SQUARE', 'RECTANGLE'):
        shape = 'rectangle'
        area = (size_x * sx) * (size_y * sy)
    else:
        shape = 'disk'
        # The sizes are the diameters of the ellipse
        area = math.pi / 4.0 * (size_x * sx) * (size_y * sy)
    if area == 0.0:
        raise ConversionError('the area light is degenerate')
    # Mitsuba rectangles and disks span [-1, 1] locally
    local = Matrix.Diagonal((size_x / 2.0, size_y / 2.0, 1.0)).to_4x4()
    radiance = _colored(power_to_radiance(data.energy, area), color)
    emitter = {'type': 'area', 'radiance': export_ctx.spectrum(radiance)}
    if data.spread < math.pi - 1e-6:
        if not _supports_lamp() or data.spread <= 0.0:
            export_ctx.scene_loss('light_spread', f'Light "{b_light.name_full}": '
                                  'this variant cannot sample the requested spread. '
                                  'Using 180 degrees.')
        else:
            # See AreaLight::copy_to_kernel. For very small a, subtracting
            # tan(a) - a loses precision. Cycles uses its leading term.
            a = data.spread * 0.5
            tangent = math.tan(a)
            emitter.update({
                'type': 'blender_lamp', 'mode': 'AREA_SPREAD',
                'tan_half_spread': tangent,
                'normalize_spread': 1.0 / (tangent - a) if a > 0.05 else 3.0 / a**3,
            })
    # The null BSDF lets camera and BSDF rays collect lamp emission
    # and continue. Boolean shadow queries need a separate exclusion.
    return {
        'type': shape,
        # Blender area lights emit along -Z, Mitsuba shapes along +Z
        'flip_normals': True,
        'to_world': export_ctx.transform_matrix(matrix_world @ local),
        'emitter': emitter,
        'bsdf': {'type': 'null'},
    }


def is_portal(b_light):
    '''Whether a Blender light is a Cycles light portal: an area light that
    emits nothing and only guides the sampling of the world background.'''
    # In a viewport depsgraph the evaluated Light can retain the default
    # even after the original has been marked as a portal. Use the original
    # switch and keep the evaluated geometry for animated transforms.
    data = getattr(b_light.data, 'original', b_light.data)
    cycles = getattr(data, 'cycles', None)
    return b_light.data.type == 'AREA' and \
        bool(getattr(cycles, 'is_portal', False))


def _convert_portal(export_ctx, b_light, matrix_world):
    data = b_light.data
    size_x = data.size
    if data.shape in ('SQUARE', 'DISK'):
        size_y = data.size
    elif data.shape in ('RECTANGLE', 'ELLIPSE'):
        size_y = data.size_y
    else:
        raise ConversionError(f'area light shape {data.shape} is not '
                              'supported')
    if data.shape in ('DISK', 'ELLIPSE'):
        # Mitsuba portals are rectangular. The enclosing rectangle covers
        # the same opening, since portals only guide the sampling.
        export_ctx.log(f'Portal "{b_light.name_full}" is elliptic. '
                       'Exporting its bounding rectangle.', 'INFO')
    obj_scale = matrix_world.to_scale()
    if size_x * obj_scale.x * size_y * obj_scale.y == 0.0:
        raise ConversionError('the portal is degenerate')

    # Mitsuba portals are emitters spanning [-1, 1] locally and facing +Z,
    # Blender area lights face -Z
    local = Matrix.Diagonal((size_x / 2.0, size_y / 2.0, 1.0)).to_4x4()
    flip = Matrix.Rotation(math.pi, 4, 'X')
    return {
        'type': 'portal',
        'to_world': export_ctx.transform_matrix(matrix_world @ flip @ local),
    }


_converters = {
    'POINT': _convert_point,
    'SPOT': _convert_spot,
    'SUN': _convert_sun,
    'AREA': _convert_area,
}


# Emitters that no ray can intersect. Mitsuba rejects a visibility property
# on them, and cameras never see them anyway.
_delta_emitters = ('point', 'spot', 'directional')


def exclude_lamp_shadow(shape):
    """A Cycles light is absent from shadow and ambient occlusion tests.

    This is independent of the lamp's Use Shadow setting, which controls
    occlusion of the light that it emits. Keep the shape for BSDF hits.
    """
    import mitsuba as mi
    if (shape.get('visibility') != 'primary'
            and hasattr(getattr(mi, 'RayMask', None), 'Shadow')
            and hasattr(mi.Shape, 'visibility_mask')):
        shape['visible_shadow'] = False


def convert_light(export_ctx, b_light, matrix_world=None):
    '''Convert a Blender light object into a Mitsuba plugin dict. Returns
    None for a light that contributes nothing to the render. Raises
    ConversionError for unsupported lights.'''
    if matrix_world is None:
        matrix_world = b_light.matrix_world
    if is_portal(b_light):
        return _convert_portal(export_ctx, b_light, matrix_world)
    converter = _converters.get(b_light.data.type)
    if converter is None:
        raise ConversionError(f'light type {b_light.data.type} is not '
                              'supported')
    if b_light.data.energy == 0.0:
        export_ctx.log(f'Light "{b_light.name_full}" has zero power. '
                       'Skipping it.', 'INFO')
        return None
    visibility = ray_visibility(b_light, True)
    if visibility is None:
        export_ctx.log(f'Light "{b_light.name_full}" is hidden from every '
                       'ray type. Skipping it.', 'INFO')
        return None
    # Only the cycles_lights shape evaluates IES profiles per direction
    data = b_light.data
    ies = [] if data.type in ('POINT', 'SPOT') else None
    # Soft Falloff uses a finite facing disk. Its emitter knows the distance
    # to each sampled point or intersection, in unchanged scene units.
    disk_point_or_spot = (ies is not None and data.shadow_soft_size > 0.0
                          and getattr(data, 'use_soft_falloff', True))
    lambertian_area = data.type == 'AREA' and data.spread >= math.pi - 1e-6
    falloff = [] if disk_point_or_spot or lambertian_area else None
    factor = light_node_factor(export_ctx, b_light, matrix_world, ies, falloff)
    # Cycles applies both the light properties and its emission node tree.
    gain = 2.0 ** float(getattr(data, 'exposure', 0.0))
    if not getattr(data, 'normalize', True):
        # Light.area() implements BKE_light_area, including the special
        # cases for sun disks, zero-radius lights and scaled ellipses.
        if hasattr(data, 'area'):
            gain *= data.area(matrix_world=matrix_world)
        else:
            export_ctx.scene_loss('light_normalization', f'Light "{data.name}": '
                                  'this Blender has no Light.area(). Using normalized power.')
    temperature = (data.temperature_color if getattr(data, 'use_temperature', False)
                   else (1.0, 1.0, 1.0))
    color = [gain * c * f * t for c, f, t in zip(data.color, factor, temperature)]
    if data.energy < 0.0 or any(c < 0 or not math.isfinite(c) for c in color):
        raise ConversionError('negative or nonfinite light emission is unsupported')
    if max(color) <= 0.0:
        export_ctx.log(f'Light "{b_light.name_full}" emits nothing through its '
                       'node tree. Skipping it.', 'INFO')
        return None
    if ies:
        emitter = converter(export_ctx, b_light, matrix_world, color, ies[0])
    else:
        emitter = converter(export_ctx, b_light, matrix_world, color)

    if falloff:
        endpoint = emitter['emitter'] if lambertian_area else emitter
        endpoint['distance_exponent'], endpoint['distance_smooth'] = falloff[0]
    cycles = getattr(data, 'cycles', None)
    max_nee_bounces = getattr(cycles, 'max_bounces', 1024)
    if max_nee_bounces < 1024:
        endpoint = emitter.get('emitter', emitter)
        export_ctx.apply_light_bounce_limit(endpoint, data.name, max_nee_bounces)
    if not getattr(data, 'use_shadow', True):
        area_emitter = emitter.get('emitter') if data.type == 'AREA' else None
        nee_only = not getattr(cycles, 'use_multiple_importance_sampling', True)
        export_ctx.apply_light_shadow_setting(area_emitter, data.name, nee_only)

    if emitter['type'] in _delta_emitters:
        if (data.type == 'SUN' and 0.0 < data.angle < math.pi
                and getattr(cycles, 'use_multiple_importance_sampling', False)
                and max_nee_bounces == 1024 and getattr(data, 'use_shadow', True)
                and visibility in ('all', 'secondary')):
            export_ctx.finite_suns.append((emitter, visibility))
        if visibility == 'primary':
            export_ctx.log(f'Light "{b_light.name_full}" is only visible '
                           'to camera rays. Skipping it.', 'INFO')
            return None
    elif visibility != 'all':
        # The light is a shape carrying an area emitter, and the shape owns
        # the visibility
        emitter['visibility'] = visibility
    if 'emitter' in emitter:
        exclude_lamp_shadow(emitter)
    return emitter


def export_light(export_ctx, light_instance):
    '''Convert a depsgraph light instance and add it to the scene dict.
    In strict mode, never silently skip an unsupported light.'''
    from ...io.exporter.export_context import ExportLoss
    b_light = light_instance.object
    try:
        params = convert_light(export_ctx, b_light,
                               light_instance.matrix_world.copy())
    except ExportLoss:
        raise
    except Exception as e:
        export_ctx.scene_loss('light_dropped', f'Failed to export light '
                              f'"{b_light.name_full}": {e}. Skipping it.')
        return
    if params is None:
        return
    if (b_light.data.type == 'AREA' and params.get('emitter') is not None
            and params.get('visibility', 'all') in {'all', 'primary'}):
        check_emitter_camera_visibility(export_ctx, light_instance)
    if ((params['type'] == 'cycles_lights' or
         (b_light.data.type == 'AREA' and params.get('emitter') is not None))
            and getattr(getattr(b_light.data, 'cycles', None),
                        'use_multiple_importance_sampling', False)):
        export_ctx.mark_camera_hidden_emitter(params, light_instance)
    if params['type'] == 'cycles_lights':
        export_ctx.add_cycles_light(params)
        return params
    if export_ctx.export_ids:
        prefix = 'portal' if params['type'] == 'portal' else 'emit'
        export_ctx.data_add(params, name=f'{prefix}-{b_light.name_full}')
    else:
        export_ctx.data_add(params)
    return params
