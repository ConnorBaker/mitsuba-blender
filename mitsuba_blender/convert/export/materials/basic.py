'''Converters for the basic Cycles BSDF nodes: Diffuse, Glossy, Glass,
Refraction, Transparent and Translucent.'''

import math

from . import node_converter
from ._resolve import Constant, eval_color, eval_float, resolve, scalar_from_socket
from .textures import convert_normal_input, _math
from .autobump import reference

# Mapping from MULTI_GGX is an approximation which diverges with high roughness
_DISTRIBUTIONS = {
    'BECKMANN': 'beckmann',
    'GGX': 'ggx',
    'ASHIKHMIN_SHIRLEY': 'beckmann',
    'MULTI_GGX': 'ggx',
}
_HANDLED_DISTRIBUTION = ('BECKMANN', 'GGX')


def eval_microfacet_roughness(export_ctx, socket, stack, *, alpha=False):
    """Clamp Cycles' perceptual roughness and square only for alpha inputs."""
    value = eval_float(export_ctx, socket, stack=stack)
    if isinstance(value, dict):
        clamp = 'clip(in[0], 0, 1)'
        expr = f'tmp[0] = {clamp}; tmp[0] * tmp[0]' if alpha else clamp
        return _math(expr, value)
    value = min(max(value, 0.0), 1.0)
    return value * value if alpha else value


@node_converter('BSDF_DIFFUSE')
def convert_diffuse(export_ctx, ref):
    node = ref.node
    roughness = node.inputs['Roughness']
    value = eval_float(export_ctx, roughness, stack=ref.stack)
    if isinstance(value, dict) or value >= 1e-5 or getattr(export_ctx, 'automatic_bump', None):
        if export_ctx.use_cycles_surface:
            from .openpbr import _normal, require_rgb
            require_rgb('blender_principled')
            # Cycles uses the same compensated Oren-Nayar closure for
            # Diffuse and Principled. Disable the dielectric lobe.
            params = {
                'type': 'blender_principled', 'two_sided': True,
                'base_color': eval_color(export_ctx, node.inputs['Color'], stack=ref.stack),
                'diffuse_roughness': value, 'spec_ior_level': 0.,
                'bump_map_correction': export_ctx.bump_map_correction,
                **reference(export_ctx),
            }
            normal = _normal(export_ctx, ref, node.inputs['Normal'])
            if normal is not None:
                params['normalmap'] = normal
            return params
        export_ctx.scene_loss('diffuse_roughness',
            f'Ignoring roughness on Diffuse node "{node.name}". '
            'The Cycles surface model supports rough diffuse shading.')
    bsdf = {
        'type': 'twosided',
        'bsdf': {
            'type': 'diffuse',
            'reflectance': eval_color(export_ctx, node.inputs['Color'], stack=ref.stack),
        },
    }
    return convert_normal_input(export_ctx, node.inputs['Normal'], bsdf, stack=ref.stack)


@node_converter('BSDF_GLOSSY')
def convert_glossy(export_ctx, ref):
    node = ref.node
    if export_ctx.use_cycles_surface and node.distribution in ('BECKMANN', 'GGX', 'MULTI_GGX'):
        from .reflection import has_microfacet_shader, microfacet_closure
        if has_microfacet_shader('glossy'):
            return microfacet_closure(export_ctx, ref, 'glossy')
    alpha = eval_microfacet_roughness(export_ctx, node.inputs['Roughness'], ref.stack, alpha=True)
    anisotropy = scalar_from_socket(export_ctx, node.inputs['Anisotropy'], stack=ref.stack)
    anisotropy = min(max(anisotropy, -0.99), 0.99)
    if abs(anisotropy) > 1e-4 and node.inputs['Tangent'].is_linked:
        export_ctx.scene_loss('glossy_tangent',
            f'Glossy node "{node.name}" requires a custom tangent.')
    rotation = node.inputs['Rotation']
    if rotation.is_linked or rotation.default_value != 0.0:
        export_ctx.scene_loss('glossy_rotation',
            f'Glossy node "{node.name}": anisotropy rotation is '
            'not supported; ignoring it.')

    if isinstance(alpha, float) and alpha == 0.0:
        params = {'type': 'conductor'}
    else:
        if node.distribution not in _HANDLED_DISTRIBUTION:
            export_ctx.scene_loss('glossy_distribution',
                f'Approximating distribution "{node.distribution}" with "{_DISTRIBUTIONS[node.distribution]}".')

        params = {
            'type': 'roughconductor',
            'distribution': _DISTRIBUTIONS[node.distribution],
        }
        if abs(anisotropy) < 1e-4:
            params['alpha'] = alpha
        elif not isinstance(alpha, float):
            export_ctx.scene_loss('glossy_anisotropy',
                f'Glossy node "{node.name}": anisotropy is not '
                'supported with a textured roughness; ignoring '
                'it.')
            params['alpha'] = alpha
        else:
            # Cycles' anisotropy mapping: the aspect ratio stretches alpha
            # along the tangent, a negative value swaps the axes
            aspect = math.sqrt(1.0 - 0.9 * abs(anisotropy))
            alpha_u, alpha_v = alpha / aspect, alpha * aspect
            if anisotropy < 0.0:
                alpha_u, alpha_v = alpha_v, alpha_u
            params['alpha_u'] = alpha_u
            params['alpha_v'] = alpha_v
    params['specular_reflectance'] = eval_color(export_ctx,
                                                node.inputs['Color'],
                                                stack=ref.stack)
    return convert_normal_input(export_ctx, node.inputs['Normal'],
                                {'type': 'twosided', 'bsdf': params}, stack=ref.stack)


def _glass_axes(ctx, ref, params):
    """Cycles 5.3 uses signed anisotropy for Glass, unlike Principled."""
    inputs = ref.node.inputs
    if 'Thin Film Thickness' in inputs:
        thickness = eval_float(ctx, inputs['Thin Film Thickness'], stack=ref.stack)
        if isinstance(thickness, dict) or thickness > 0:
            ctx.scene_loss('glass_thin_film', f'Glass "{ref.node.name}" requires '
                           'thin-film interference.')
    if 'Anisotropy' not in inputs or 'alpha' not in params:
        return
    a = eval_float(ctx, inputs['Anisotropy'], stack=ref.stack)
    if not isinstance(a, dict) and abs(a) <= 1e-4:
        return
    rotation = eval_float(ctx, inputs['Rotation'], stack=ref.stack)
    if (inputs['Tangent'].is_linked or isinstance(rotation, dict) or
            abs(4 * rotation - round(4 * rotation)) > 1e-6):
        ctx.scene_loss('glass_tangent', f'Glass "{ref.node.name}" requires a '
                       'custom tangent or a rotation outside quarter turns.')
        rotation = 0
    rough = params.pop('alpha')
    if isinstance(a, dict):
        scale = _math('tmp[0] = clip(in[0], -0.99, 0.99); '
                      'tmp[0] < 0 ? 1 / (1 + tmp[0]) : 1 - tmp[0]', a)
    else:
        a = min(max(a, -0.99), 0.99)
        scale = 1 / (1 + a) if a < 0 else 1 - a
    if isinstance(rough, dict) or isinstance(scale, dict):
        u = _math('in[0] * in[1]', rough, scale)
        v = _math('in[0] / in[1]', rough, scale)
    else:
        u, v = rough * scale, rough / scale
    if round(4 * rotation) % 2:
        u, v = v, u
    params.update(alpha_u=u, alpha_v=v)


def _convert_dielectric(export_ctx, ref, transmission_only=False):
    node = ref.node
    ior = scalar_from_socket(export_ctx, node.inputs['IOR'], stack=ref.stack)
    alpha = eval_microfacet_roughness(export_ctx, node.inputs['Roughness'], ref.stack, alpha=True)
    if isinstance(alpha, float) and alpha == 0.0:
        params = {'type': 'thindielectric' if ior == 1.0 else 'dielectric'}
    else:
        if node.distribution not in _HANDLED_DISTRIBUTION:
            export_ctx.scene_loss('glass_distribution',
                f'Approximating distribution "{node.distribution}" with "{_DISTRIBUTIONS[node.distribution]}".')

        params = {
            'type': 'roughdielectric',
            'alpha': alpha,
            'distribution': _DISTRIBUTIONS[node.distribution],
        }
    params['int_ior'] = ior
    params['specular_transmittance'] = eval_color(export_ctx,
                                                  node.inputs['Color'], stack=ref.stack)
    if params['type'] != 'thindielectric':
        # Cycles does not scale transmitted radiance by 1 / eta^2, which
        # matters for single-sided panes that are crossed only once
        params['eta_scale'] = False
    if not transmission_only:
        _glass_axes(export_ctx, ref, params)
        if export_ctx.use_cycles_surface:
            # Cycles tints both lobes and interprets IOR relative to air.
            params['specular_reflectance'] = params['specular_transmittance']
            params['ext_ior'] = 1.0
    if transmission_only:
        # Blender's Refraction BSDF has no reflection lobe and no Fresnel
        # weight; the transmission keeps its (1 - F) factor here
        params['specular_reflectance'] = 0.0
    return convert_normal_input(export_ctx, node.inputs['Normal'], params, stack=ref.stack)


@node_converter('BSDF_GLASS')
def convert_glass(export_ctx, ref):
    if export_ctx.use_cycles_surface:
        from .reflection import has_microfacet_shader, microfacet_closure
        if has_microfacet_shader('glass'):
            return microfacet_closure(export_ctx, ref, 'glass')
    return _convert_dielectric(export_ctx, ref)


@node_converter('BSDF_REFRACTION')
def convert_refraction(export_ctx, ref):
    if export_ctx.use_cycles_surface:
        from ... import ConversionError
        from .openpbr import require_rgb
        require_rgb('blender_refraction')
        node = ref.node
        if node.distribution not in _HANDLED_DISTRIBUTION:
            raise ConversionError(f'Unsupported refraction distribution {node.distribution!r}.')
        params = {
            'type': 'blender_refraction',
            'distribution': _DISTRIBUTIONS[node.distribution],
            'color': eval_color(export_ctx, node.inputs['Color'], stack=ref.stack),
            'roughness': eval_float(export_ctx, node.inputs['Roughness'], stack=ref.stack),
            'ior': eval_float(export_ctx, node.inputs['IOR'], stack=ref.stack),
        }
        return convert_normal_input(export_ctx, node.inputs['Normal'], params, stack=ref.stack)
    export_ctx.scene_loss('refraction_fresnel',
        f'Refraction node "{ref.node.name}" retains a (1 - F) factor '
        'unless the paired Cycles surface model is enabled.')
    return _convert_dielectric(export_ctx, ref, transmission_only=True)


@node_converter('BSDF_TRANSPARENT')
def convert_transparent(export_ctx, ref):
    from urllib.parse import quote
    from ._resolve import Texture, _color_constant, _to_color, _unsupported_input

    node = ref.node
    socket = node.inputs['Color']
    result = resolve(export_ctx, socket, stack=ref.stack)
    owner = getattr(export_ctx, 'current_material_name', None) or node.name
    suffix = '/' + quote(owner, safe='')
    if isinstance(result, Constant):
        color = _to_color(result.value)[:3]
    elif isinstance(result, Texture) and export_ctx.use_cycles_surface:
        color = None
    else:
        if isinstance(result, Texture):
            export_ctx.scene_loss('transparent_color' + suffix,
                f'Transparent node "{node.name}" has a textured color. '
                'Using the socket value without the Cycles surface model.')
        else:
            _unsupported_input(export_ctx, socket, ref.stack, result)
        color = tuple(socket.default_value)[:3]

    if color == (1., 1., 1.):
        return {'type': 'null'}
    gray = color is not None and 0. <= color[0] == color[1] == color[2] <= 1.
    if export_ctx.use_cycles_surface and not (export_ctx.transparent_film and gray):
        from .openpbr import require_rgb
        require_rgb('thindielectric')
        if export_ctx.transparent_film:
            # Cycles writes 1 - average(product of the colored transmissions).
            # The paired path integrator still exposes a binary alpha sample.
            export_ctx.scene_loss('transparent_tint_alpha' + suffix,
                f'Transparent node "{node.name}" transmits color, but '
                'the transparent-film alpha cannot accumulate RGB extinction.')
        tint = result.params if color is None else _color_constant(export_ctx, color)
        # Equal IORs force Fresnel reflection to zero at every angle and
        # leave a pure, tinted null event for both camera and shadow rays.
        return {'type': 'thindielectric', 'int_ior': 1., 'ext_ior': 1.,
                'specular_reflectance': 0., 'specular_transmittance': tint}

    if not gray:
        export_ctx.scene_loss('transparent_tint' + suffix,
            f'Transparent node "{node.name}" loses tint in a scalar opacity mask. '
            'Enable the Cycles surface model for RGB transmission.')
    # A scalar coverage mask over an absorber preserves grayscale alpha.
    return {
        'type': 'mask',
        'opacity': export_ctx.spectrum([1.0 - min(max(x, 0.), 1.) for x in color]),
        'bsdf': {
            'type': 'diffuse',
            'reflectance': export_ctx.spectrum(0.0),
        },
    }


@node_converter('BSDF_TRANSLUCENT')
def convert_translucent(export_ctx, ref):
    import mitsuba as mi
    node = ref.node
    if (mi.is_rgb and not mi.is_polarized and
            mi.PluginManager.instance().plugin_type('translucent') == mi.ObjectType.BSDF):
        bsdf = {'type': 'translucent',
                'color': eval_color(export_ctx, node.inputs['Color'], stack=ref.stack)}
        return convert_normal_input(export_ctx, node.inputs['Normal'], bsdf, stack=ref.stack)
    export_ctx.scene_loss('translucent_bsdf',
        f'Approximating Translucent node "{node.name}" with a '
        'thin principled BSDF.')
    bsdf = {
        'type': 'principledthin',
        'base_color': eval_color(export_ctx, node.inputs['Color'], stack=ref.stack),
        'diff_trans': 2.0,
    }
    return convert_normal_input(export_ctx, node.inputs['Normal'], bsdf, stack=ref.stack)
