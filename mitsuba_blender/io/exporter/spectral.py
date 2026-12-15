"""Mark RGB node graphs at the boundaries of paired spectral materials."""

# Blender evaluates these graphs in scene-linear RGB. Other fields, including
# actual tabulated spectra, must keep their own spectral interpretation.
_RGB_GRAPHS = frozenset({
    'ambient_occlusion', 'bitmap', 'blender_blackbody', 'blender_color',
    'blender_geometry', 'blender_image', 'blender_projection',
    'blender_voronoi', 'blender_wavelength', 'checkerboard', 'color_ramp',
    'gradient', 'layer_weight', 'math', 'mesh_attribute', 'mix_color',
    'noise_texture', 'rgb_curve', 'tex_noise', 'uv_wrapper',
})
_REFLECTANCE = {
    'blender_principled': ('base_color', 'spec_tint', 'sheen_tint',
                           'clearcoat_tint', 'thin_subsurface_color'),
    'blender_glass': ('color',),
    'blender_layered_emission': ('clearcoat_tint', 'sheen_tint'),
    'blender_thin_glass': ('color', 'spec_tint'),
    'blender_refraction': ('color',),
    'blender_glossy': ('color',),
}


def reconstruct_rgb_graphs(data):
    """Return the export dictionary with explicit RGB reconstruction fields.

    Only transform the final color socket. Intermediate channels, normals,
    and data maps stay in their original domain. Rebuild only dictionaries
    on changed paths. Preserve references, packed buffers and shared inputs.
    """
    memo = {}

    def visit(node):
        if not isinstance(node, dict):
            return node
        if id(node) in memo:
            return memo[id(node)]
        output = node
        plugin = node.get('type')
        emitter = plugin in ('area', 'blender_lamp', 'blender_layered_emission')
        sockets = _REFLECTANCE.get(plugin, ())
        for key, value in node.items():
            if not isinstance(value, dict):
                continue
            updated = visit(value)
            field = updated.get('type')
            radiance = emitter and key == 'radiance'
            if (radiance or key in sockets) and field in _RGB_GRAPHS:
                # The renderer already has spectral bitmap reflectance.
                if radiance or field != 'bitmap':
                    role = 'blender_rgb_radiance' if radiance else 'blender_rgb_reflectance'
                    updated = {'type': role, 'color': updated}
            if updated is not value:
                if output is node:
                    output = node.copy()
                output[key] = updated
        memo[id(node)] = output
        return output

    return visit(data)
