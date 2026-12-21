"""Blender 5.3 microfacet and microfiber closures."""

from numpy import float32

from ... import ConversionError
from . import node_converter
from ._resolve import eval_color, eval_float
from .openpbr import _enabled, _normal, cycles_parameters, require_rgb
from .textures import convert_normal_input
from .autobump import reference


def has_microfacet_shader(kind):
    """The first paired release only includes the Principled closure."""
    import mitsuba as mi
    return mi.PluginManager.instance().plugin_type(f'blender_{kind}') == mi.ObjectType.BSDF


def microfacet_closure(ctx, ref, kind):
    metallic = kind == 'metallic'
    shader = f'blender_{kind}'
    require_rgb(shader)
    node = ref.node

    def scalar(name):
        return eval_float(ctx, node.inputs[name], stack=ref.stack)

    def color(name):
        return eval_color(ctx, node.inputs[name], stack=ref.stack)

    if node.distribution not in ('BECKMANN', 'GGX', 'MULTI_GGX'):
        raise ConversionError(f'Unsupported {kind} distribution {node.distribution!r}.')
    params = {
        'type': shader,
        'distribution': node.distribution.lower(),
        'roughness': scalar('Roughness'),
        'anisotropy': scalar('Anisotropy') if 'Anisotropy' in node.inputs else 0.,
    }
    a = params['anisotropy']
    if isinstance(a, dict) or (a > 0. if metallic else abs(a) > 1e-4):
        if node.inputs['Tangent'].is_linked:
            ctx.scene_loss(f'{kind}_tangent', f'Node "{node.name}" needs a custom tangent frame.')
        params['rotation'] = scalar('Rotation')
    if 'Thin Film Thickness' in node.inputs:
        thickness = scalar('Thin Film Thickness')
        if kind == 'glass' and (isinstance(thickness, dict) or thickness > float32(.1)):
            from mitsuba.python.ad.bsdfs.blender_glass import BlenderGlass
            if (not getattr(BlenderGlass, 'supports_thin_film_ggx', False)
                    or node.distribution != 'GGX' or isinstance(a, dict) or abs(a) > 1e-4):
                ctx.scene_loss('glass_thin_film', f'Glass "{node.name}" needs the paired '
                               'isotropic single-scatter GGX thin-film renderer.')
            else:
                from ...thin_film import color_matrix
                params.update(anisotropy=0., thin_film_thickness=thickness,
                              thin_film_ior=scalar('Thin Film IOR'),
                              thin_film_xyz_to_rgb=','.join(format(x, '.9g') for x in color_matrix()))
        elif kind != 'glass' and _enabled(thickness):
            ctx.scene_loss(f'{kind}_thin_film', f'Node "{node.name}" needs thin-film interference.')
    if metallic:
        if node.fresnel_type == 'F82':
            params.update(fresnel='f82', base_color=color('Base Color'), edge_tint=color('Edge Tint'))
        elif node.fresnel_type == 'PHYSICAL_CONDUCTOR':
            # The RGB renderer evaluates n and k as unbounded three-channel
            # fields. The color resolver preserves vector sockets and values
            # above one without applying a display transform.
            params.update(fresnel='conductor', ior=color('IOR'), extinction=color('Extinction'))
        else:
            raise ConversionError(f'Unsupported Metallic Fresnel model {node.fresnel_type!r}.')
    else:
        params['color'] = color('Color')
        if kind == 'glass':
            params['ior'] = scalar('IOR')
    result = convert_normal_input(ctx, node.inputs['Normal'], params, stack=ref.stack)
    # Generic normal/bump wrappers have their own hemisphere policy. Keep this
    # correction restricted to the standalone isotropic lobe on a smooth mesh.
    if result is params and not isinstance(a, dict) and a == 0.:
        if kind == 'glass':
            from mitsuba.python.ad.bsdfs.blender_glass import BlenderGlass
            supported = getattr(BlenderGlass, 'supports_isotropic_glass_correction', False)
        else:
            from mitsuba.python.ad.bsdfs.blender_reflection import BlenderReflection
            supported = getattr(BlenderReflection, 'supports_isotropic_bump_correction', False)
        if supported:
            params['bump_map_correction'] = ctx.bump_map_correction
    return result


@node_converter('BSDF_METALLIC')
def convert_metallic(ctx, ref):
    if not ctx.use_cycles_surface:
        raise ConversionError('Metallic BSDF requires the paired Cycles surface model.')
    return microfacet_closure(ctx, ref, 'metallic')


@node_converter('BSDF_SHEEN')
def convert_sheen(ctx, ref):
    if not ctx.use_cycles_surface:
        raise ConversionError('Sheen BSDF requires the paired Cycles surface model.')
    node = ref.node
    if node.distribution != 'MICROFIBER':
        raise ConversionError(f'Unsupported Sheen distribution {node.distribution!r}.')
    # A black, specular-free substrate isolates the existing microfiber
    # lobe. This keeps Cycles' sampling, roughness and shading-normal rules.
    params = {
        'type': 'blender_principled', 'two_sided': True, **cycles_parameters(),
        'base_color': 0., 'spec_ior_level': 0., 'sheen': 1.,
        'sheen_tint': eval_color(ctx, node.inputs['Color'], stack=ref.stack),
        'sheen_roughness': eval_float(ctx, node.inputs['Roughness'], stack=ref.stack),
        'bump_map_correction': ctx.bump_map_correction,
        **reference(ctx),
    }
    normal = _normal(ctx, ref, node.inputs['Normal'])
    if normal is not None:
        params['normalmap'] = normal
    return params
