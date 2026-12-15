"""Render settings shared by direct export and Blender's Mitsuba engine."""


def _cycles_path(cycles):
    # Cycles B permits direct lighting and B further scatters. Mitsuba
    # max_depth=1 sees emitters only, so the first scatter needs depth 2.
    params = {'type': 'path', 'max_depth': cycles.max_bounces + 2,
              'transparent_max_depth': cycles.transparent_max_bounces}
    for key in ('direct', 'indirect'):
        clamp = getattr(cycles, f'sample_clamp_{key}')
        if clamp > 0:
            params[f'clamp_{key}'] = float(clamp)
    if cycles.blur_glossy > 0:
        params['blur_glossy'] = float(cycles.blur_glossy)

    # The paired path integrator accepts user-facing Cycles limits only
    # in its explicit emulation mode. Older unflagged keys had different
    # counting semantics and remain invalid. In particular, zero matters.
    limits = {f'{lobe}_max_depth': getattr(cycles, f'{lobe}_bounces')
              for lobe in ('diffuse', 'glossy', 'transmission')}
    if min(limits.values()) < cycles.max_bounces:
        params.update(cycles_lobe_limits=True, **limits)
    return params


def _paths(integrator):
    """Return every combined path integrator, or [] for an unsupported tree."""
    kind = integrator.get('type')
    if kind == 'path':
        return [integrator]
    if kind in ('aov', 'stokes', 'moment'):
        children = [child for child in integrator.values() if isinstance(child, dict)]
        groups = [_paths(child) for child in children]
        if groups and all(groups):
            return [path for group in groups for path in group]
    return []


def convert_integrator(ctx, scene):
    render = scene.render
    cycles = getattr(scene, 'cycles', None)
    ctx.use_cycles_path = False
    if render.engine == 'MITSUBA':
        settings = scene.mitsuba
        integrator = settings.integrator_to_dict()
        if settings.use_cycles_path and not settings.custom_integrator.strip():
            paths = _paths(integrator)
            if not paths or cycles is None:
                raise ValueError('Cycles path settings require an enabled Cycles '
                                 'add-on and a path integrator.')
            ctx.use_cycles_path = True
            for path in paths:
                path.update(_cycles_path(cycles))
    elif render.engine == 'CYCLES' and cycles is not None:
        ctx.use_cycles_path = True
        integrator = _cycles_path(cycles)
    else:
        # Preserve the non-Cycles fallback without opting into emulation.
        integrator = {'type': 'path',
                      'max_depth': cycles.max_bounces + 2 if cycles else 12}
        if cycles is not None:
            for key in ('direct', 'indirect'):
                clamp = getattr(cycles, f'sample_clamp_{key}')
                if clamp > 0:
                    integrator[f'clamp_{key}'] = float(clamp)
    paths = _paths(integrator)
    if render.film_transparent:
        if not paths:
            ctx.scene_loss('film_transparent',
                f'Integrator {integrator.get("type")!r} does not support '
                'transparent film. The background will be visible.')
        else:
            for path in paths:
                path['film_transparent'] = True
    ctx.transparent_film = any(p.get('film_transparent', False) for p in paths)
    # A scene can upgrade this dictionary to volpath as media are found.
    ctx.shader_integrator = integrator
    return integrator
