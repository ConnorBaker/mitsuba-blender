"""Match Cycles' flat analytic-light and emissive-triangle probabilities."""

import math

import numpy as np


def triangle_area(mesh, placement):
    """Sum area over the emitted triangles in world space."""
    import mitsuba as mi

    params = mi.traverse(mesh)
    positions = np.asarray(params['positions'], dtype=np.float64)
    faces = np.asarray(params['faces'])
    if 'position_index' in params:
        index = np.asarray(params['position_index'])
        if index.size:
            faces = index[faces]
    transform = None if placement is None else np.asarray(placement.matrix, dtype=np.float64)[:3, :3]
    areas = []
    for start in range(0, len(faces), 65536):
        triangle = positions[faces[start:start + 65536]]
        edges = triangle[:, 1:, :] - triangle[:, :1, :]
        if transform is not None:
            edges = edges @ transform.T
        areas.append(float(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).sum()))
    return math.fsum(areas)


def _visible_for_lighting(entry):
    return entry.get('visibility', 'all') in ('all', 'secondary')


def _analytic_weight(entry):
    plugin = entry.get('type', '')
    if plugin in ('point', 'spot', 'directional', 'constant', 'envmap'):
        return float(entry.get('sampling_weight', 1.))
    if plugin == 'cycles_lights':
        return sum(key.startswith('p') and key[1:].isdigit() for key in entry)
    if plugin in ('disk', 'rectangle') and 'emitter' in entry:
        return float(entry['emitter'].get('sampling_weight', 1.))
    return 0.


def apply_flat_emitter_weights(scene, meshes):
    """Give each family half the probability when both are available."""
    if any(area is None or not math.isfinite(area) or area <= 0.
           or 'sampling_weight' in entry['emitter'] for entry, area in meshes):
        return
    analytic = math.fsum(_analytic_weight(node) for node in scene.values()
                         if isinstance(node, dict) and _visible_for_lighting(node))
    normalization = (analytic or 1.) / math.fsum(area for _, area in meshes)
    for entry, area in meshes:
        entry['emitter'] = dict(entry['emitter'], sampling_weight=area * normalization)
