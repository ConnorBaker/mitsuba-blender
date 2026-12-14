"""Reverse the parameter conventions of the paired Blender closures."""

from ... import ConversionError
from . import material_converter, texture_converter


def _set_vector(builder, socket, props, key):
    """Retain unbounded complex IOR coefficients and their editable vector sockets."""
    from mitsuba import Properties
    if key not in props:
        socket.default_value = (1., 1., 1.)
        return
    kind = props.type(key)
    if kind == Properties.Type.Float:
        socket.default_value = (float(props[key]),) * 3
    elif kind in (Properties.Type.Color, Properties.Type.Vector):
        socket.default_value = tuple(props[key])
    elif kind == Properties.Type.ResolvedReference:
        idx = props[key].index()
        child = builder.child_props(idx)
        if child.plugin_name() == 'srgb':
            _set_vector(builder, socket, child, 'color')
            return
        value = builder.convert_texture(idx)
        if value is None:
            raise ConversionError(f'Cannot reconstruct conductor field {key!r}.')
        builder.link(value, socket)
    else:
        raise ConversionError(f'Unexpected {kind!r} for conductor {key!r}.')


@texture_converter('srgb')
def convert_srgb(builder, props):
    # Mitsuba stores the coefficients in scene-linear RGB.
    node = builder.node('ShaderNodeRGB')
    builder.set_color(node.outputs[0], props, 'color', default=(1., 1., 1.))
    return node.outputs[0]


@material_converter('blender_glossy', 'blender_metallic', 'blender_glass')
def convert_microfacet(builder, props):
    plugin = props.plugin_name()
    metallic = plugin == 'blender_metallic'
    glass = plugin == 'blender_glass'
    node = builder.node({'blender_glossy': 'ShaderNodeBsdfAnisotropic',
                         'blender_glass': 'ShaderNodeBsdfGlass',
                         'blender_metallic': 'ShaderNodeBsdfMetallic'}[plugin])
    node.distribution = props.get('distribution', 'multi_ggx' if metallic else 'ggx').upper()
    builder.set_float(node.inputs['Roughness'], props, 'roughness', default=0. if glass else .5)
    for name in ('Anisotropy', 'Rotation'):
        if name in node.inputs:
            builder.set_float(node.inputs[name], props, name.lower(), default=0.)
        elif name.lower() in props:
            raise ConversionError(f'Blender lacks {name} on {node.bl_idname}.')
    if metallic:
        fresnel = props.get('fresnel', 'f82')
        if fresnel == 'f82':
            node.fresnel_type = 'F82'
            builder.set_color(node.inputs['Base Color'], props, 'base_color', (.5,) * 3)
            builder.set_color(node.inputs['Edge Tint'], props, 'edge_tint', (1.,) * 3)
        elif fresnel == 'conductor':
            node.fresnel_type = 'PHYSICAL_CONDUCTOR'
            _set_vector(builder, node.inputs['IOR'], props, 'ior')
            _set_vector(builder, node.inputs['Extinction'], props, 'extinction')
        else:
            raise ConversionError(f'Unsupported Metallic Fresnel model {fresnel!r}.')
    else:
        builder.set_color(node.inputs['Color'], props, 'color', ((1. if glass else .8),) * 3)
        if glass:
            builder.set_float(node.inputs['IOR'], props, 'ior', default=1.5)
            if 'thin_film_thickness' in props:
                from ...thin_film import check_working_space
                if 'Thin Film Thickness' not in node.inputs or 'Thin Film IOR' not in node.inputs:
                    raise ConversionError('Blender lacks Glass thin-film support.')
                check_working_space(props)
                builder.set_float(node.inputs['Thin Film Thickness'], props, 'thin_film_thickness')
                builder.set_float(node.inputs['Thin Film IOR'], props, 'thin_film_ior', default=1.33)
    return node.outputs['BSDF']


@material_converter('translucent')
def convert_translucent(builder, props):
    node = builder.node('ShaderNodeBsdfTranslucent')
    builder.set_color(node.inputs['Color'], props, 'color', (1.,) * 3)
    return node.outputs['BSDF']


@material_converter('blender_thin_glass')
def convert_thin_glass(builder, props):
    node = builder.node('ShaderNodeBsdfPrincipled')
    if 'Thin Wall' not in node.inputs:
        raise ConversionError('Thin Wall requires a supporting Blender release.')
    node.inputs['Thin Wall'].default_value = True
    node.inputs['Transmission Weight'].default_value = 1.
    builder.set_float(node.inputs['IOR'], props, 'ior', default=1.5)
    builder.set_float(node.inputs['Roughness'], props, 'roughness', default=.5)
    builder.set_color(node.inputs['Base Color'], props, 'color', (1.,) * 3)
    builder.set_color(node.inputs['Specular Tint'], props, 'spec_tint', (1.,) * 3)
    return node.outputs['BSDF']


@material_converter('blender_principled')
def convert_principled(builder, props):
    from mitsuba import Properties
    node = builder.node('ShaderNodeBsdfPrincipled')
    node.distribution = 'MULTI_GGX' if props.get('multiscatter', True) else 'GGX'
    if 'thin_film_thickness' in props:
        from ...thin_film import check_working_space
        if 'Thin Film Thickness' not in node.inputs or 'Thin Film IOR' not in node.inputs:
            raise ConversionError('Blender lacks Principled thin-film support.')
        check_working_space(props)
        builder.set_float(node.inputs['Thin Film Thickness'], props, 'thin_film_thickness')
        builder.set_float(node.inputs['Thin Film IOR'], props, 'thin_film_ior', default=1.33)
    if 'thin_subsurface' in props:
        if 'Thin Wall' not in node.inputs:
            raise ConversionError('Blender lacks Thin Wall subsurface support.')
        if 'thin_subsurface_color' in props:
            raise ConversionError('Principled uses Base Color for thin subsurface scattering.')
        node.inputs['Thin Wall'].default_value = True
        builder.set_float(node.inputs['Subsurface Weight'], props, 'thin_subsurface')
        builder.set_float(node.inputs['Subsurface Anisotropy'], props,
                          'thin_subsurface_anisotropy', default=0.)
    for name, key, default in (
        ('IOR', 'eta', 1.5), ('Roughness', 'roughness', .5),
        ('Metallic', 'metallic', 0.), ('Specular IOR Level', 'spec_ior_level', .5),
        ('Anisotropic', 'anisotropic', 0.), ('Anisotropic Rotation', 'anisotropic_rot', 0.),
        ('Diffuse Roughness', 'diffuse_roughness', 0.), ('Transmission Weight', 'transmission', 0.),
        ('Coat Weight', 'clearcoat', 0.), ('Coat Roughness', 'clearcoat_roughness', 0.),
        ('Coat IOR', 'clearcoat_ior', 1.5), ('Sheen Weight', 'sheen', 0.),
        ('Sheen Roughness', 'sheen_roughness', .5), ('Alpha', 'alpha', 1.),
    ):
        if name in node.inputs:
            builder.set_float(node.inputs[name], props, key, default=default)
        elif key in props:
            raise ConversionError(f'Blender lacks {name} on {node.bl_idname}.')
    spec = 1. if props.get('cycles_tables', False) else 0.
    for name, key, default in (
        ('Base Color', 'base_color', .5), ('Specular Tint', 'spec_tint', spec),
        ('Coat Tint', 'clearcoat_tint', 1.), ('Sheen Tint', 'sheen_tint', 1.),
    ):
        builder.set_color(node.inputs[name], props, key, default=(default,) * 3)
    for name, key in [('Normal', 'normalmap'), ('Coat Normal', 'clearcoat_normalmap')]:
        if key in props:
            normal = builder.node('ShaderNodeNormalMap')
            source, parameter = props, key
            if props.type(key) == Properties.Type.ResolvedReference:
                child = builder.child_props(props[key].index())
                if child.plugin_name() == 'blender_tangent':
                    # Cycles orients its Normal Map node on the incident
                    # side automatically. Import the original map once.
                    source, parameter = child, 'normal'
            builder.set_color(normal.inputs['Color'], source, parameter, default=(.5, .5, 1.))
            builder.link(normal.outputs['Normal'], node.inputs[name])
    cycles = getattr(builder.bl_mat, 'cycles', None)
    if hasattr(cycles, 'use_bump_map_correction'):
        cycles.use_bump_map_correction = props.get('bump_map_correction', True)
    return node.outputs['BSDF']
