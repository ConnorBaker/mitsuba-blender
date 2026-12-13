"""Names shared by the surface, volume and displacement exporters."""


def material_id(material, ctx):
    state = getattr(ctx, 'bindings', None)
    suffix = state.suffix(material) if state is not None else ''
    if suffix:
        return 'bound-' + _material_id(material) + suffix
    return _material_id(material)


def _material_id(material):
    """An injective material key after the parser's dot-to-underscore substitution.

    Linked libraries can all contain Surface. Blender's library datablock
    names are distinct within the file. Only non-ordinary names need encoding,
    so existing references like mat-Surface retain their spelling.
    """
    name = material.name
    library = getattr(material, 'library', None)
    if library is not None:
        return f'linked-mat-{library.name.encode().hex()}-{name.encode().hex()}'
    if '.' in name or name.endswith(('-shadowless', '-primary')):
        return f'encoded-mat-{name.encode().hex()}'
    return f'mat-{name}'
