"""Map Blender sockets directly to the paired RGB Cycles shader.

The Principled node is not an OpenPBR material. In particular, the
transmission tint, anisotropy mapping and specular level are different.
Keep the two front ends distinct, sharing the renderer's GGX lobes.
"""

from ... import ConversionError
from ._resolve import eval_color, eval_float
from .textures import _math, convert_normal_input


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


def check_transmission(ctx, ref, transmission, metallic):
    """5.3 inputs can appear inside a nested group. Ignore inactive lobes."""
    if not _enabled(transmission) or metallic == 1.0:
        return
    inputs = ref.node.inputs

    def active(name):
        inp = inputs.get(name)
        return inp is not None and _enabled(eval_float(ctx, inp, stack=ref.stack))

    if active('Thin Wall'):
        ctx.scene_loss('principled_thin_wall',
                       f'Node "{ref.node.name}" requires Thin Wall transmission. '
                       'A single thick interface would refract differently.')
    elif active('Transmission Dispersion Scale') and active('Transmission Dispersion Abbe Number'):
        ctx.scene_loss('principled_dispersion',
                       f'Node "{ref.node.name}" requires wavelength-dependent dispersion.')


def _normal(ctx, ref, socket):
    if not socket.is_linked:
        return None
    marker = {}
    wrapped = convert_normal_input(ctx, socket, marker, ref.stack)
    if wrapped is marker:
        # A neutral normal, a constant bump or an already reported loss.
        return None
    if wrapped.get('type') == 'normalmap' and wrapped.get('bsdf') is marker:
        return wrapped['normalmap']
    ctx.scene_loss('principled_normal', f'Could not represent "{socket.name}" of '
                   f'"{ref.node.name}" as one tangent-space normal field.')
    return None


def _emission(ctx, ref, alpha, layered):
    inputs = ref.node.inputs
    strength = eval_float(ctx, inputs['Emission Strength'], stack=ref.stack)
    if not _enabled(strength) or not _enabled(alpha):
        return None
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
        ctx.scene_loss('principled_layered_emission', f'Node "{ref.node.name}" '
                       'requires angle-dependent coat or sheen attenuation of emission.')
    return {'type': 'area', 'radiance': radiance, 'twosided': True}


def convert_cycles_principled(ctx, ref):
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
        raise ConversionError('A spatially varying Principled IOR is unsupported.')
    params = {
        'type': 'blender_principled',
        **profile,
        'eta': max(ior, 1e-5),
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
    }
    if params['metallic'] == 1.0:
        params['transmission'] = 0.0
    transmission = params['transmission']
    params['two_sided'] = not _enabled(transmission)
    check_transmission(ctx, ref, transmission, params['metallic'])
    if params['metallic'] != 1.0 and transmission != 1.0 and _enabled(scalar('Subsurface Weight')):
        ctx.scene_loss('principled_subsurface', f'Node "{node.name}" needs a BSSRDF.')
    if _enabled(scalar('Thin Film Thickness', 0.0)):
        ctx.scene_loss('principled_thin_film', f'Node "{node.name}" needs thin-film interference.')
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
    return {'bsdf': params, 'emitter': _emission(ctx, ref, alpha,
                                                 coat or _enabled(params['sheen']))}
