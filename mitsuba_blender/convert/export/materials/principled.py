'''Converter for the Principled BSDF shader node.

The core parameters map onto Mitsuba's principled BSDF. Emission becomes a
separate area emitter dict, an Alpha below one wraps the BSDF in a mask,
and the Normal input wraps it in normalmap/bumpmap adapters.
'''

from . import node_converter, openpbr
from ._resolve import Constant, Texture, Unsupported, eval_color, eval_float, resolve, scalar_from_socket, vector_from_socket
from .textures import convert_normal_input, _math


def _spec_tint(export_ctx, ref):
    '''Blender tints the specular highlight with a color (white means
    untinted) while Mitsuba blends from white toward the base color hue,
    so the distance from white becomes the tint amount.'''
    node = ref.node
    socket = node.inputs['Specular Tint']
    result = resolve(export_ctx, socket, stack=ref.stack)
    if isinstance(result, Constant):
        return 1.0 - min(result.value[:3])
    return 1.0 - min(vector_from_socket(export_ctx, ref, socket)[:3])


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
        'clearcoat_gloss':
            1.0 - scalar_from_socket(export_ctx, node.inputs['Coat Roughness'],
                                  stack),
    }

    spec_trans = params['spec_trans']
    openpbr.check_transmission(export_ctx, ref, spec_trans, params['metallic'])
    if isinstance(spec_trans, dict) or spec_trans > 0.0:
        # Blender drives transmission with the IOR input; Mitsuba shares a
        # single eta between reflection and refraction. Transmissive
        # materials must stay one-sided.
        ior = scalar_from_socket(export_ctx, node.inputs['IOR'], stack)
        params['eta'] = max(ior, 1.0 + 1e-3)
        # Cycles does not scale transmitted radiance by 1 / eta^2
        params['eta_scale'] = False
        bsdf = params
    else:
        # Cycles derives the reflectance at normal incidence from the IOR
        # (clamped away from zero, so IOR 0 gives F0 = 1) and doubles it
        # per unit of Specular IOR Level; Mitsuba's 'specular' is F0 / 0.08
        ior = max(scalar_from_socket(export_ctx, node.inputs['IOR'], stack), 1e-5)
        level = scalar_from_socket(export_ctx,
                                   node.inputs['Specular IOR Level'], stack)
        f0 = min(((ior - 1.0) / (ior + 1.0)) ** 2 * 2.0 * level, 0.99)
        params['specular'] = max(f0 / 0.08, 1e-3)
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
