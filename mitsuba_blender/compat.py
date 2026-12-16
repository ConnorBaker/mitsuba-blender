'''Blender version compatibility layer.

This is the only module allowed to inspect bpy.app.version. Whenever a
Blender release renames an API that the addon uses, the branch belongs
here, with a fallback for the oldest supported release (4.2 LTS).
'''


def _has_node_switch(data):
    # Materials and worlds always use nodes from 5.0. Lights followed
    # in 5.1. Even reading the obsolete switch now emits a warning.
    import bpy
    return bpy.app.version < (5, 0, 0) or (
        bpy.app.version < (5, 1, 0) and isinstance(data, bpy.types.Light))


def uses_nodes(data):
    """Whether a material, world or light shades with its node tree."""
    return data.node_tree is not None and (
        not _has_node_switch(data) or getattr(data, 'use_nodes', True))


def ensure_node_tree(data):
    """Enable node-based shading where optional and return its tree."""
    if _has_node_switch(data):
        data.use_nodes = True
    return data.node_tree


def image_colorspace(image):
    """Canonical names across OCIO configurations, including Blender 5.3 IDs."""
    settings = image.colorspace_settings
    if settings.is_data:
        return 'Non-Color'
    interop_id = getattr(settings, 'interop_id', None)
    if interop_id in {'srgb_rec709_scene', 'srgb_rec709_display'}:
        return 'sRGB'
    if interop_id in {'lin_rec709_scene', 'lin_rec709_display'}:
        return 'Linear Rec.709'
    if interop_id == 'data':
        return 'Non-Color'
    return settings.name


def set_image_data(image):
    """Use the active OCIO config's data role, even if hidden in the UI."""
    image.colorspace_settings.is_data = True


def supports_coincident_cycles_bump_taps(cycles):
    """Whether the verified Cycles SVM nested-bump behavior applies."""
    import bpy
    return bpy.app.version == (5, 3, 1) and getattr(cycles, 'shading_system', None) is False
