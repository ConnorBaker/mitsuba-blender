"""Map Blender sockets directly to the paired RGB Cycles shader.

The Principled node is not an OpenPBR material. In particular, the
transmission tint, anisotropy mapping and specular level are different.
Keep the two front ends distinct, sharing the renderer's GGX lobes.
"""

from numpy import float32

from ... import ConversionError
from ._resolve import eval_color, eval_float
from .textures import _math, convert_normal_input
from .autobump import reference


def require_rgb(shader):
    import mitsuba as mi

    if not mi.is_rgb or mi.is_polarized:
        raise ConversionError(
            f'{shader} needs a JIT RGB variant, got {mi.variant()!r}. '
            'Spectral and polarized conversion is unsupported.')
    if mi.PluginManager.instance().plugin_type(shader) != mi.ObjectType.BSDF:
        raise ConversionError(f'The installed renderer lacks {shader!r} for '
                              f'{mi.variant()!r}. Select the paired JIT RGB renderer.')


def cycles_parameters():
    """Keep dictionaries usable on the first paired renderer as well."""
    require_rgb('blender_principled')
    from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
    if getattr(BlenderPrincipledBSDF, 'supports_cycles_tables', False):
        return {'cycles_tables': True}
    return {}


def _enabled(factor):
    return isinstance(factor, dict) or factor > 0.0


def check_transmission(ctx, ref, transmission, metallic, *, allow_thin_wall=False):
    """5.3 inputs can appear inside a nested group. Ignore inactive lobes."""
    if not _enabled(transmission) or metallic == 1.0:
        return False
    inputs = ref.node.inputs

    def active(name):
        inp = inputs.get(name)
        return inp is not None and _enabled(eval_float(ctx, inp, stack=ref.stack))

    socket = inputs.get('Thin Wall')
    thin_wall = eval_float(ctx, socket, stack=ref.stack) if socket is not None else 0.
    if _enabled(thin_wall):
        from .reflection import has_microfacet_shader
        if (allow_thin_wall and not isinstance(thin_wall, dict) and
                has_microfacet_shader('thin_glass')):
            return True
        ctx.scene_loss('principled_thin_wall',
                       f'Node "{ref.node.name}" requires Thin Wall transmission. '
                       'The paired slab model supports a constant switch, '
                       'with no coat, sheen or mapped normal.')
    elif active('Transmission Dispersion Scale') and active('Transmission Dispersion Abbe Number'):
        ctx.scene_loss('principled_dispersion',
                       f'Node "{ref.node.name}" requires wavelength-dependent dispersion.')
    return False


def _thin_wall(params, alpha):
    """Layer the uncoated Principled metallic, opaque and thin-glass terms."""
    def blend(weight, first, second):
        if not isinstance(weight, dict):
            if weight <= 0.:
                return first
            if weight >= 1.:
                return second
        return {'type': 'blendbsdf', 'weight': weight, 'bsdf1': first, 'bsdf2': second}

    # Cycles computes the slab weights from the base color directly. Its
    # two interfaces include absorption, with no directional IOR scaling.
    glass = {'type': 'blender_thin_glass', 'color': params['base_color'],
             'spec_tint': params['spec_tint'], 'ior': params['eta'],
             'roughness': params['roughness']}
    opaque = {**params, 'metallic': 0., 'transmission': 0., 'two_sided': True}
    opaque.pop('alpha', None)
    substrate = blend(params['transmission'], opaque, glass)
    result = blend(params['metallic'], substrate, {**opaque, 'metallic': 1.})
    if alpha != 1.:
        result = {'type': 'mask', 'opacity': alpha, 'bsdf': result}
    return result


def _normal(ctx, ref, socket):
    if not socket.is_linked:
        return None
    marker = {}
    wrapped = convert_normal_input(ctx, socket, marker, ref.stack, paired_frame=True)
    if wrapped is marker:
        # A neutral normal, a constant bump or an already reported loss.
        return None
    if wrapped.get('type') == 'normalmap' and wrapped.get('bsdf') is marker:
        return wrapped['normalmap']
    ctx.scene_loss('principled_normal', f'Could not represent "{socket.name}" of '
                   f'"{ref.node.name}" as one tangent-space normal field.')
    return None


def principled_layers(params):
    return _enabled(params['clearcoat']) or _enabled(params['sheen'])


def principled_emission(ctx, ref, alpha, layered, *, surface=None):
    """Resolve Cycles emission independently of the selected reflection model."""
    inputs = ref.node.inputs
    strength = eval_float(ctx, inputs['Emission Strength'], stack=ref.stack,
                          explicit_color=True)
    if not _enabled(strength) or not _enabled(alpha):
        return None
    # Cycles principled_bsdf_emission applies saturatef(alpha) before
    # weighting emission. The BSDF already clamps its copy. A linked
    # scalar input can escape the nominal [0, 1] socket range.
    alpha = (_math('clip(in[0], 0, 1)', alpha) if isinstance(alpha, dict)
             else min(1., max(0., alpha)))
    radiance = eval_color(ctx, inputs['Emission Color'], stack=ref.stack)
    for factor in (strength, alpha):
        if factor == 1.0:
            continue
        if not isinstance(factor, dict) and radiance.get('type') == 'rgb':
            radiance = ctx.spectrum([v * factor for v in radiance['value']])
        else:
            radiance = _math('in[0] * in[1]', radiance, factor)
    if radiance.get('type') == 'rgb' and max(radiance['value']) == 0.0:
        return None
    if layered:
        from .layered_emission import attenuate
        radiance = attenuate(ctx, ref.node, radiance, surface)
    return {'type': 'area', 'radiance': radiance, 'twosided': True}


def convert_cycles_principled(ctx, ref, *, owner_local_skin=False):
    profile = cycles_parameters()
    node = ref.node

    def scalar(name, default=None):
        inp = node.inputs.get(name)
        if inp is None and default is not None:
            return default
        return eval_float(ctx, inp, stack=ref.stack)

    def color(name):
        return eval_color(ctx, node.inputs[name], stack=ref.stack)

    ior = scalar('IOR')
    if isinstance(ior, dict):
        from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
        if not getattr(BlenderPrincipledBSDF, 'supports_ior_fields', False):
            raise ConversionError('A spatially varying Principled IOR requires the '
                                  'paired renderer with IOR fields.')
    params = {
        'type': 'blender_principled',
        **profile,
        'eta': ior if isinstance(ior, dict) else max(ior, 1e-5),
        'base_color': color('Base Color'),
        'metallic': scalar('Metallic'),
        'roughness': scalar('Roughness'),
        'diffuse_roughness': scalar('Diffuse Roughness', 0.0),
        'spec_ior_level': scalar('Specular IOR Level'),
        'spec_tint': color('Specular Tint'),
        'anisotropic': scalar('Anisotropic'),
        'anisotropic_rot': scalar('Anisotropic Rotation'),
        'transmission': scalar('Transmission Weight'),
        'clearcoat': scalar('Coat Weight'),
        'clearcoat_roughness': scalar('Coat Roughness'),
        'clearcoat_ior': scalar('Coat IOR'),
        'clearcoat_tint': color('Coat Tint'),
        'sheen': scalar('Sheen Weight'),
        'sheen_roughness': scalar('Sheen Roughness'),
        'sheen_tint': color('Sheen Tint'),
        'multiscatter': node.distribution == 'MULTI_GGX',
        'bump_map_correction': ctx.bump_map_correction,
        **reference(ctx),
    }
    if params['metallic'] == 1.0:
        params['transmission'] = 0.0
    transmission = params['transmission']
    params['two_sided'] = not _enabled(transmission)
    layered = principled_layers(params)
    thin_wall = check_transmission(
        ctx, ref, transmission, params['metallic'],
        allow_thin_wall=not layered and not node.inputs['Normal'].is_linked
        and 'bump_reference' not in params)
    if not owner_local_skin and params['metallic'] != 1.0 and transmission != 1.0:
        subsurface = scalar('Subsurface Weight')
        if _enabled(subsurface):
            # Thin Wall also affects opaque surfaces with no glass lobe.
            # It selects a diffuse two-hemisphere model in Cycles 5.3.1.
            sheet = thin_wall if _enabled(transmission) else scalar('Thin Wall', 0.)
            if isinstance(sheet, dict) or not sheet:
                ctx.scene_loss('principled_subsurface', f'Node "{node.name}" needs a BSSRDF '
                               'or a constant Thin Wall switch.')
            else:
                from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
                if not getattr(BlenderPrincipledBSDF, 'supports_thin_subsurface', False):
                    raise ConversionError('Thin Wall subsurface requires the paired '
                                          'renderer with diffuse sheet support.')
                params['thin_subsurface'] = subsurface
                params['thin_subsurface_anisotropy'] = scalar('Subsurface Anisotropy')
    thickness = scalar('Thin Film Thickness', 0.)
    # Match the strict comparison with 0.1f in Cycles 5.3.1 svm/types.h.
    if isinstance(thickness, dict) or thickness > float32(.1):
        from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
        if (not getattr(BlenderPrincipledBSDF, 'supports_dielectric_film', False)
                or not profile.get('cycles_tables') or _enabled(params['metallic'])
                or _enabled(transmission) or 'thin_subsurface' in params):
            ctx.scene_loss('principled_thin_film', f'Node "{node.name}" requires '
                           'paired thin-film support on an opaque dielectric.')
        else:
            from ...thin_film import color_matrix
            params.update(thin_film_thickness=thickness,
                          thin_film_ior=scalar('Thin Film IOR'),
                          thin_film_xyz_to_rgb=','.join(format(x, '.9g') for x in color_matrix()))
    if _enabled(params['anisotropic']) and node.inputs['Tangent'].is_linked:
        ctx.scene_loss('principled_tangent', f'Node "{node.name}" needs a custom tangent frame.')
    if node.distribution not in ('MULTI_GGX', 'GGX'):
        raise ConversionError(f'Unsupported Principled distribution {node.distribution!r}.')

    alpha = scalar('Alpha')
    if alpha != 1.0:
        params['alpha'] = alpha
    normal = _normal(ctx, ref, node.inputs['Normal'])
    if normal is not None:
        params['normalmap'] = normal
    coat = _enabled(params['clearcoat'])
    if coat:
        normal = _normal(ctx, ref, node.inputs['Coat Normal'])
        if normal is not None:
            params['clearcoat_normalmap'] = normal
    return {'bsdf': _thin_wall(params, alpha) if thin_wall else params,
            'emitter': principled_emission(ctx, ref, alpha, layered, surface=params)}
