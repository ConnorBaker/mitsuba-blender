"""Collect static Cycles particle-hair ribbons from Blender's evaluated path cache."""

from itertools import chain

import numpy as np


def enabled(ctx, obj):
    return (ctx.use_cycles_ribbons and ctx.deg is not None and len(obj.particle_systems) > 0
            and ctx.deg.scene_eval.cycles_curves.shape == 'RIBBONS'
            and any(p.settings.type == 'HAIR' and p.settings.render_type == 'PATH'
                    for p in obj.particle_systems))


def attach_coordinates(ctx, obj, bsdf, entry, placement):
    """Give procedural shaders the same attribute names as the source mesh."""
    import mitsuba as mi
    from .materials import coordinates

    used = set(coordinates._attributes(ctx.data_get(bsdf), ctx, set()))
    generated, local = coordinates._GENERATED, coordinates._OBJECT
    if used - {generated, local}:
        ctx.scene_loss('ribbon_attributes', 'This hair material needs unavailable mesh attributes.')
    if used & {generated, local}:
        entry['to_object'] = ctx.transform_matrix(placement).inverse()
    if generated in used:
        scale, offset = coordinates._texture_space(obj.data)
        entry['generated_scale'] = mi.ScalarVector3f(*map(float, scale))
        entry['generated_offset'] = mi.ScalarVector3f(*map(float, offset))


def _uniform_scale(matrix):
    linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
    gram = linear.T @ linear
    scale_squared = np.trace(gram) / 3
    if (scale_squared <= 0 or not np.isfinite(gram).all()
            or not np.allclose(gram / scale_squared, np.eye(3), atol=1e-6, rtol=2e-6)):
        return None
    return float(np.sqrt(scale_squared))


def options(ctx, inst, psys, emitter):
    """Use the paired path only on a backend that supports this geometry."""
    import mitsuba as mi

    curves = ctx.deg.scene_eval.cycles_curves
    fallback = ('Omitting this hair instance.' if inst.is_instance else
                'Using round linear strands.')
    if (not (mi.variant() or '').startswith('cuda_') or
            mi.PluginManager.instance().plugin_type('ribboncurve') != mi.ObjectType.Shape):
        ctx.scene_loss('ribbon_backend', 'This backend lacks ribboncurve. ' + fallback)
        return None
    scale = _uniform_scale(inst.matrix_world)
    if (scale is None or emitter is not None
            or (inst.is_instance and _uniform_scale(inst.object.matrix_world) is None)):
        ctx.scene_loss('ribbon_geometry', 'Nonuniform scales and mesh emitters are unsupported '
                      'on hair ribbons. ' + fallback)
        return None
    render = ctx.deg.mode == 'RENDER'
    settings = psys.settings
    if not render:
        # Blender does not invalidate the viewport graph when render-only
        # settings change. Either ID can reveal a different final sampling.
        candidates = (settings, settings.original)
        step_mismatch = any(candidate.render_step != settings.display_step
                            for candidate in candidates)
        child_mismatch = settings.child_type != 'NONE' and (
            settings.display_percentage != 100 or
            any(candidate.rendered_child_count != settings.child_percent
                for candidate in candidates))
        if step_mismatch or child_mismatch:
            ctx.scene_loss('ribbon_viewport', 'Particle hair uses the viewport path cache. '
                           'Pass the render dependency graph to export the final strands.')
    return 1 << min(curves.subdivisions, 4), scale, render


def _radii(points, settings, scale):
    # Parameterize a strand by accumulated distance. The uniform scale cancels
    # in its normalized arc length, including when the object was mirrored.
    delta = np.diff(points, axis=1)
    length = np.sqrt(np.sum(delta * delta, axis=2))
    distance = np.zeros(points.shape[:2], np.float32)
    np.cumsum(length, axis=1, out=distance[:, 1:])
    total = distance[:, -1:]
    u = np.divide(distance, total, out=np.zeros_like(distance), where=total > 0)
    f = 1 - u
    shape = settings.shape
    if shape < 0:
        f **= 1 + shape
    elif shape == 1:
        f = (u == 0).astype(np.float32)
    elif shape > 0:
        f **= 1 / (1 - shape)
    radius = .5 * scale * settings.radius_scale * (
        settings.tip_radius + (settings.root_radius - settings.tip_radius) * f)
    if settings.use_close_tip:
        radius[:, -1] = 0
    return radius


def collect(ctx, obj, psys, scale, render, *, placement=None):
    settings = psys.settings
    parents, children = len(psys.particles), len(psys.child_particles)
    if not render:
        children = int(children * settings.display_percentage / 100)
    # Cycles excludes parents when children are active. The RNA indices still
    # include the skipped parents at the front of the cache.
    first = parents if children and settings.child_type != 'NONE' else 0
    count = parents + children - first
    steps = settings.render_step if render else settings.display_step
    keys = (1 << steps) + 1
    if settings.kink == 'SPIRAL':
        keys += settings.kink_extra_steps
    if keys * count > np.iinfo(np.uint32).max:
        raise ValueError('The hair system exceeds the packed curve index range.')

    points = np.empty((count, keys, 4), dtype=np.float32)
    matrix = ctx.axis_mat
    if placement is not None:
        # RNA returns the source object's world-space cache even on a
        # collection instance. Place it once, including reflected copies.
        matrix = matrix @ placement @ obj.matrix_world.inverted()
    axis = np.asarray(matrix, dtype=np.float32)
    start = 0
    # RNA supplies individual world positions. Vectorize length and radius
    # calculations over batches without retaining millions of Python vectors.
    batch = max(1, 65536 // keys)
    for lo in range(first, first + count, batch):
        hi = min(lo + batch, first + count)
        coords = (psys.co_hair(obj, particle_no=idx, step=i)
                  for idx in range(lo, hi) for i in range(keys))
        xyz = np.fromiter(chain.from_iterable(coords), np.float32,
                          count=3 * keys * (hi - lo)).reshape(-1, keys, 3)
        # Beyond a trimmed child's cache, RNA returns all zeros. Cycles
        # carries forward the last key. Keep genuine roots at the origin.
        present = np.any(xyz != 0, axis=2)
        if not present[:, -1].all():
            suffix = (~present[:, ::-1]).cumprod(axis=1).sum(axis=1)
            for row in np.flatnonzero(suffix):
                if suffix[row] != keys:
                    xyz[row, -suffix[row]:] = xyz[row, -suffix[row] - 1]
        # Keep zero-length curves so strand indices match the Cycles cache.
        # A strip with coincident keys has zero area and cannot be hit.
        chunk = points[start:start + len(xyz)]
        chunk[:, :, :3] = xyz @ axis[:3, :3].T + axis[:3, 3]
        chunk[:, :, 3] = _radii(xyz, settings, scale)
        start += len(xyz)
    offsets = np.arange(start + 1, dtype=np.uint32) * keys
    return points[:start].reshape(-1, 4), offsets
