'''Converter for the Principled BSDF shader node.

The core parameters map onto Mitsuba's principled BSDF. Emission becomes a
separate area emitter dict, an Alpha below one wraps the BSDF in a mask,
and the Normal input wraps it in normalmap/bumpmap adapters.
'''

from functools import lru_cache

from . import node_converter, openpbr
from ._resolve import Constant, Texture, Unsupported, eval_color, eval_float, resolve, scalar_from_socket, vector_from_socket
from .textures import convert_normal_input, _math


@lru_cache(maxsize=8)
def _native_ior_fields(variant):
    """Older native Principled plugins only take scalar eta and specular."""
    import mitsuba as mi
    if not mi.is_rgb or mi.is_polarized:
        return False
    try:
        mi.load_dict({'type': 'principled', 'specular': {'type': 'checkerboard'}})
    except (RuntimeError, TypeError):
        return False
    return True


def _ior_input(ctx, socket, stack):
    import mitsuba as mi
    keep = socket.is_linked and _native_ior_fields(mi.variant())
    return scalar_from_socket(ctx, socket, stack, keep_spatial=keep)


def _specular(ior, level):
    """The native Disney parameter is F0 / 0.08. Apply the scalar
    exporter's bounds independently at each shading point."""
    if isinstance(ior, dict) or isinstance(level, dict):
        return _math('tmp[0] = max(in[0], 0.00001); '
                     'tmp[1] = (tmp[0] - 1) / (tmp[0] + 1); '
                     'max(min(tmp[1] * tmp[1] * 2 * in[1], 0.99) / 0.08, 0.001)',
                     ior, level)
    ior = max(ior, 1e-5)
    f0 = min(((ior - 1.0) / (ior + 1.0)) ** 2 * 2.0 * level, .99)
    return max(f0 / .08, 1e-3)


def _spec_tint(export_ctx, ref):
    '''Blender tints the specular highlight with a color (white means
    untinted) while Mitsuba blends from white toward the base color hue,
    so the distance from white becomes the tint amount.'''
    node = ref.node
    socket = node.inputs['Specular Tint']
    result = resolve(export_ctx, socket, stack=ref.stack)
    if isinstance(result, Constant):
        return 1.0 - min(result.value[:3])
    color = vector_from_socket(export_ctx, ref, socket, keep_spatial=True)
    if isinstance(color, dict):
        return _math('1 - min(min(in[0].r, in[0].g), in[0].b)', color)
    return 1.0 - min(color[:3])


def _emitter(export_ctx, ref):
    '''Build an area emitter dict from the emission inputs, or None.

    HSR (ports the second half of 41c0f71): the emission lobe is ATTENUATED
    BY ALPHA. Cycles multiplies the Principled emission by the Alpha input,
    so an alpha-cutout billboard emits only where it is opaque. Mitsuba's
    `area` emitter emits from the WHOLE shape regardless of what the BSDF
    does, and the `mask` wrapper `convert_principled` builds from Alpha
    covers only the BSDF -- so without this the cut-away part of the
    billboard goes on emitting. Measured on the fork branch at 1.2772 ->
    1.0373 against Cycles.

    The first half of 41c0f71 -- reading Alpha from the image texture's
    OUTPUT SOCKET rather than treating every read as a colour read -- is not
    ported: upstream already threads the output socket to every converter
    (`_resolve.resolve` -> `converter(export_ctx, ref, source)`) and
    `convert_image_texture` bakes an alpha-only image for it.
    '''
    node = ref.node
    strength = scalar_from_socket(export_ctx, node.inputs['Emission Strength'],
                               ref.stack)
    if strength <= 0.0:
        return None
    alpha = eval_float(export_ctx, node.inputs['Alpha'], stack=ref.stack)
    if not isinstance(alpha, dict) and alpha <= 0.0:
        return None
    result = resolve(export_ctx, node.inputs['Emission Color'],
                     stack=ref.stack)
    if isinstance(result, Texture):
        params = result.params
        if strength != 1.0:
            params = _math('in[0] * in[1]', params, strength)
        params = _attenuate_by_alpha(params, alpha)
        return {
                'type': 'area',
                'radiance': params,
                'twosided' : True,
                }
    if isinstance(result, Unsupported):
        export_ctx.scene_loss('principled_emission',
            f'{result.reason}; ignoring the emission of node '
            f'"{node.name}"')
        return None
    radiance = [c * strength for c in result.value[:3]]
    if max(radiance) == 0.0:
        return None
    if isinstance(alpha, dict):
        return {
                'type': 'area',
                'radiance': _attenuate_by_alpha(
                    {'type': 'rgb', 'value': radiance}, alpha),
                'twosided': True,
                }
    if alpha != 1.0:
        radiance = [c * alpha for c in radiance]
        if max(radiance) == 0.0:
            return None
    return {
            'type': 'area',
            'radiance': export_ctx.spectrum(radiance),
            'twosided': True,
            }


def _attenuate_by_alpha(radiance, alpha):
    '''`radiance * alpha`, where either may be a texture dict.'''
    if not isinstance(alpha, dict) and alpha == 1.0:
        return radiance
    return _math('in[0] * in[1]', radiance, alpha)


@node_converter('BSDF_PRINCIPLED')
def convert_principled(export_ctx, ref):
    if export_ctx.use_cycles_surface:
        return openpbr.convert_cycles_principled(export_ctx, ref)
    node = ref.node
    stack = ref.stack
    params = {
        'type': 'principled',
        'base_color': eval_color(export_ctx, node.inputs['Base Color'],
                                 stack=stack),
        'roughness': eval_float(export_ctx, node.inputs['Roughness'],
                                stack=stack),
        'metallic': eval_float(export_ctx, node.inputs['Metallic'],
                               stack=stack),
        'anisotropic': eval_float(export_ctx, node.inputs['Anisotropic'],
                                  stack=stack),
        'spec_tint': _spec_tint(export_ctx, ref),
        'spec_trans': eval_float(export_ctx,
                                 node.inputs['Transmission Weight'],
                                 stack=stack),
        'sheen': eval_float(export_ctx, node.inputs['Sheen Weight'],
                            stack=stack),
        'sheen_tint': eval_float(export_ctx, node.inputs['Sheen Tint'],
                                 stack=stack),
        'clearcoat': eval_float(export_ctx, node.inputs['Coat Weight'],
                                stack=stack),
    }
    coat_roughness = scalar_from_socket(export_ctx, node.inputs['Coat Roughness'],
                                        stack, keep_spatial=True)
    params['clearcoat_gloss'] = (_math('1 - in[0]', coat_roughness)
                                 if isinstance(coat_roughness, dict) else 1. - coat_roughness)

    spec_trans = params['spec_trans']
    openpbr.check_transmission(export_ctx, ref, spec_trans, params['metallic'])
    ior = _ior_input(export_ctx, node.inputs['IOR'], stack)
    if isinstance(spec_trans, dict) or spec_trans > 0.0:
        # Blender drives transmission with the IOR input; Mitsuba shares a
        # single eta between reflection and refraction. Transmissive
        # materials must stay one-sided.
        params['eta'] = (_math('max(in[0], 1.001)', ior)
                         if isinstance(ior, dict) else max(ior, 1.001))
        if spec_trans != 1. and params['metallic'] != 1.:
            level = eval_float(export_ctx, node.inputs['Specular IOR Level'], stack=stack)
            if level != .5:
                export_ctx.scene_loss('principled_specular_transmission',
                    f'Node "{node.name}" requires independent reflective and transmissive '
                    'IORs. The native Principled shader uses the transmission IOR for both.')
        # Cycles does not scale transmitted radiance by 1 / eta^2
        params['eta_scale'] = False
        bsdf = params
    else:
        level = _ior_input(export_ctx, node.inputs['Specular IOR Level'], stack)
        params['specular'] = _specular(ior, level)
        if params['metallic'] == 1.0 and params['roughness'] == 0.0:
            # Simplify to a perfect conductor
            params = {'type': 'conductor', 'material': 'none',
                      'specular_reflectance': params['base_color']}
        bsdf = {'type': 'twosided', 'bsdf': params}

    bsdf = convert_normal_input(export_ctx, node.inputs['Normal'], bsdf, stack)

    alpha = eval_float(export_ctx, node.inputs['Alpha'], stack=stack)
    if isinstance(alpha, dict) or alpha < 1.0:
        bsdf = {'type': 'mask', 'opacity': alpha, 'bsdf': bsdf}

    return {'bsdf': bsdf, 'emitter': _emitter(export_ctx, ref)}
