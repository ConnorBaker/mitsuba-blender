"""A physical-plausibility pass over the finished scene dict.

WHY THIS EXISTS. A mirrored area lamp exported with NEGATIVE radiance -- Blender's own 4.1
splash scene ships two -- and nothing noticed. Not the exporter, not the loader, not the
render: Mitsuba built the scene, rendered it, and returned an image in which two lamps
SUBTRACTED light. The defect was found only because a debugging dump happened to print the
emitter table, and the number had a minus sign in front of it.

That is the general failure this module addresses, and the specific bug is now fixed at its
source in `lights.py`. What was missing was any check that the thing being handed to Mitsuba
is physically meaningful at all. Every individual converter is careful; nothing looks at the
result.

WHAT IT CHECKS, and why only these:

  * NON-FINITE numbers anywhere. A NaN or an inf is never intended and propagates silently
    through a render into a black or white pixel that looks like a different bug entirely.

  * NEGATIVE emitter quantities (`radiance`, `intensity`, `irradiance`). Negative light has
    no physical meaning; Cycles cannot produce it, since it builds emitting areas from axis
    LENGTHS.

  * NON-POSITIVE indices of refraction (`int_ior`, `ext_ior`). An IOR of zero or less is not
    a material.

  * NEGATIVE roughness (`alpha`, `alpha_u`, `alpha_v`, `roughness`).

  * ONE MESH FILE CLAIMED IN TWO SPACES. A `.ply` this exporter writes is either WORLD-BAKED
    -- the shape renders the file's raw coordinates -- or LOCAL, with a `to_world` supplied by
    the shape itself or by the `instance` that places its shapegroup. Both readings of the same
    path in one scene is a contradiction on its face: the file was written twice and only the
    last writer's space survives on disk, so every shape that wanted the other one is wrong.
    This is a STRUCTURAL check, not a physical one, and it is here because the defect it catches
    produced no warning, no missing asset and no visibly broken image -- see `geometry.py`, where
    26 of 170 exported shapes were left pointing at geometry in the wrong space, one of them a
    710 m occluder standing outside the camera frustum and across the interior's shadow rays.

WHAT IT DELIBERATELY DOES NOT CHECK, because a wrong check is worse than none. Emitter
quantities are only inspected where they can be evaluated STATICALLY -- a literal, an `rgb`
or `spectrum` value, an arithmetic node's constant input, or a wrapper that nests another
`radiance`. A texture graph is not evaluated: a bitmap's contents are unknown here, so a
negative cannot be proven or ruled out and claiming either would be a lie. Subtrees that are
not radiometric at all (`uv`, `to_world`, and friends) are skipped entirely, because
negative numbers are perfectly ordinary there -- a UV mapping offset of -1 is not a defect,
and an earlier draft of this check flagged one.

HOW IT REPORTS. Through `export_ctx.log(..., 'WARN', key=...)`, which raises `ExportLoss` by
default: an exported scene that differs from the Blender scene must not render silently.
Each class of violation has its own loss key so one can be accepted without blinding the
others.
"""

import math

#: Keys whose subtree is not a radiometric quantity, so a negative value there is ordinary.
_NON_RADIOMETRIC = frozenset((
    'uv', 'to_uv', 'to_world', 'transform', 'wrap_mode', 'filter_type', 'raw',
    'flip_normals', 'face_normals', 'id', 'type', 'name', 'filename',
))

_EMITTER_QUANTITIES = ('radiance', 'intensity', 'irradiance')
_IOR_KEYS = ('int_ior', 'ext_ior')
_ROUGHNESS_KEYS = ('alpha', 'alpha_u', 'alpha_v', 'roughness')

#: Shape plugins that render a mesh loaded from `filename`.
_MESH_SHAPE_TYPES = frozenset(('ply', 'obj', 'serialized'))


def _numbers(value):
    """Every float in a scalar or a flat sequence of scalars; [] for anything else."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out.append(float(v))
            else:
                return []          # not a flat numeric sequence; leave it alone
        return out
    # numpy scalars / arrays, without importing numpy for the common case
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return [float(value)]
        if isinstance(value, np.ndarray) and value.dtype.kind in 'fiu':
            return [float(x) for x in value.ravel()]
    except Exception:
        pass
    return []


def _walk_numbers(node, path, out):
    """Every statically-known number in the tree, with the path that reaches it."""
    if isinstance(node, dict):
        for k, v in node.items():
            _walk_numbers(v, '%s.%s' % (path, k), out)
        return
    if isinstance(node, (list, tuple)) and not _numbers(node):
        for i, v in enumerate(node):
            _walk_numbers(v, '%s[%d]' % (path, i), out)
        return
    for x in _numbers(node):
        out.append((path, x))


def _radiometric_numbers(node, path, out):
    """Statically-evaluable numbers inside an emitter quantity.

    Recurses through wrappers and arithmetic nodes but stops at anything whose value is not
    knowable here (a bitmap), and skips non-radiometric children outright.
    """
    if isinstance(node, dict):
        for k, v in node.items():
            if k in _NON_RADIOMETRIC:
                continue
            _radiometric_numbers(v, '%s.%s' % (path, k), out)
        return
    if isinstance(node, (list, tuple)) and not _numbers(node):
        for i, v in enumerate(node):
            _radiometric_numbers(v, '%s[%d]' % (path, i), out)
        return
    for x in _numbers(node):
        out.append((path, x))


def validate_scene_dict(scene_data, log):
    """Check the finished scene dict; report each violation class through `log`.

    `log` is `export_ctx.log`. Returns the number of violations reported, which is only
    meaningful when the corresponding losses have been accepted -- otherwise the first
    report raises.
    """
    nonfinite, negative_emit, bad_ior, bad_rough = [], [], [], []

    for key, plugin in scene_data.items():
        if not isinstance(plugin, dict):
            continue
        root = str(key)

        nums = []
        _walk_numbers(plugin, root, nums)
        for path, x in nums:
            if not math.isfinite(x):
                nonfinite.append((path, x))

        for sub_path, sub in _iter_nodes(plugin, root):
            for qty in _EMITTER_QUANTITIES:
                if qty in sub:
                    vals = []
                    _radiometric_numbers(sub[qty], '%s.%s' % (sub_path, qty), vals)
                    negative_emit.extend((p, x) for p, x in vals if x < 0.0)
            for k in _IOR_KEYS:
                for p, x in _numbers_at(sub, k, sub_path):
                    if x <= 0.0:
                        bad_ior.append((p, x))
            for k in _ROUGHNESS_KEYS:
                for p, x in _numbers_at(sub, k, sub_path):
                    if x < 0.0:
                        bad_rough.append((p, x))

    n = 0
    n += _report_paths(log, _mesh_space_conflicts(scene_data), 'mesh_space_conflict',
                       "%d exported mesh file(s) are referenced BOTH world-baked (a shape "
                       "rendering their raw coordinates) AND in local space (a shape or "
                       "instance supplying a `to_world`). One file cannot be both, so it was "
                       "written twice and every shape expecting the other space now renders "
                       "geometry at the wrong scale and position")
    n += _report(log, nonfinite, 'nonfinite_value',
                 "%d exported value(s) are NaN or infinite. These propagate through the "
                 "render into pixels that look like an unrelated defect")
    n += _report(log, negative_emit, 'negative_radiance',
                 "%d exported emitter value(s) are NEGATIVE, which is a light that "
                 "SUBTRACTS energy. Cycles cannot produce this, so the render will not "
                 "match the reference")
    n += _report(log, bad_ior, 'nonpositive_ior',
                 "%d exported index-of-refraction value(s) are zero or negative")
    n += _report(log, bad_rough, 'negative_roughness',
                 "%d exported roughness value(s) are negative")
    return n


def _mesh_space_conflicts(scene_data):
    """Mesh files this scene reads in more than one space; see the module docstring.

    A shapegroup child is always LOCAL -- the `instance` that references the group carries the
    transform. A top-level shape is LOCAL when it carries its own `to_world` (the arrangement
    an instanced EMITTER gets, since `shapegroup` refuses to hold one) and WORLD-BAKED
    otherwise. Deliberately keyed on the filename rather than on the mesh name: the name is
    what the exporter *calls* the part, the path is what it *wrote*, and it is the path that
    two writers collide on.
    """
    spaces = {}
    for key, plugin in scene_data.items():
        if not isinstance(plugin, dict):
            continue
        if plugin.get('type') == 'shapegroup':
            for child in plugin.values():
                if isinstance(child, dict) and 'filename' in child:
                    spaces.setdefault(child['filename'], set()).add('local')
        elif plugin.get('type') in _MESH_SHAPE_TYPES and 'filename' in plugin:
            spaces.setdefault(plugin['filename'], set()).add(
                'local' if 'to_world' in plugin else 'world-baked')
    return [(f, '+'.join(sorted(kinds)))
            for f, kinds in sorted(spaces.items()) if len(kinds) > 1]


def _iter_nodes(node, path):
    """Every dict in the tree, with its path -- the plugin itself and every nested plugin."""
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            if k in _NON_RADIOMETRIC:
                continue
            yield from _iter_nodes(v, '%s.%s' % (path, k))
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _iter_nodes(v, '%s[%d]' % (path, i))


def _numbers_at(node, key, path):
    if key not in node:
        return []
    return [('%s.%s' % (path, key), x) for x in _numbers(node[key])]


def _report_paths(log, hits, key, headline):
    """`_report` for violations whose payload is a string rather than a number."""
    if not hits:
        return 0
    shown = hits[:8]
    detail = ''.join('\n    %s  [%s]' % (p, x) for p, x in shown)
    if len(hits) > len(shown):
        detail += '\n    ... and %d more' % (len(hits) - len(shown))
    log((headline % len(hits)) + ':' + detail, 'WARN', key=key)
    return len(hits)


def _report(log, hits, key, headline):
    if not hits:
        return 0
    shown = hits[:8]
    detail = ''.join('\n    %s = %g' % (p, x) for p, x in shown)
    if len(hits) > len(shown):
        detail += '\n    ... and %d more' % (len(hits) - len(shown))
    log((headline % len(hits)) + ':' + detail, 'WARN', key=key)
    return len(hits)
