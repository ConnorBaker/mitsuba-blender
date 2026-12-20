"""Preserve common Blender image lookups in the exported scene graph."""


def _image_key(field):
    if field.get('type') != 'blender_image' or 'id' in field:
        return None
    if not isinstance(field.get('filename'), str):
        return None
    values = []
    for name, value in sorted(field.items()):
        if name == 'to_uv':
            # Include the complete transform without rounding its coefficients.
            if not hasattr(value, 'matrix'):
                return None
            import numpy as np
            matrix = np.asarray(value.matrix)
            if matrix.shape != (4, 4) or matrix.dtype.kind != 'f':
                return None
            value = (matrix.dtype.str, matrix.tobytes())
        elif not isinstance(value, (str, bool)):
            return None
        values.append((name, value))
    return tuple(values)


def _field_parent(plugin):
    import mitsuba as mi
    return (bool(plugin) and hasattr(mi.ObjectType, 'Field') and
            mi.PluginManager.instance().plugin_type(plugin) == mi.ObjectType.Field)


def share_image_lookups(data):
    """Share identical, immutable blender_image leaves within one export.

    The built-in bitmap exposes editable data and to_uv parameters, so its
    occurrences must stay independent. Only share children of fields, whose
    identity is preserved by Mitsuba's optimizer. Sharing direct BSDF inputs
    could otherwise merge distinct materials and in turn their meshes.
    Respect explicit IDs and existing targets, including dictionary paths.
    """
    reserved = set(data)
    pending = [data]
    while pending:
        obj = pending.pop()
        if 'id' in obj:
            reserved.add(obj['id'])
        pending.extend(child for child in obj.values() if isinstance(child, dict))

    first = {}
    counter = 0

    def visit(node, path, parent=None):
        nonlocal counter
        if parent and path not in reserved:
            key = _image_key(node)
            if key is not None and _field_parent(parent):
                if key not in first:
                    first[key] = node.copy()
                    return first[key]
                resource = first[key]
                if 'id' not in resource:
                    while f'image-sample-{counter}' in reserved:
                        counter += 1
                    resource['id'] = f'image-sample-{counter}'
                    counter += 1
                return {'type': 'ref', 'id': resource['id']}

        result = node
        for name, child in node.items():
            if isinstance(child, dict):
                value = visit(child, f'{path}.{name}' if path else name, node.get('type'))
                if value is not child:
                    if result is node:
                        result = node.copy()
                    result[name] = value
        return result

    return visit(data, '')
