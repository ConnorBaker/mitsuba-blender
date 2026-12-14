"""Opt-in static homogeneous boxes, using one medium per spatial region."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .. import ConversionError


@dataclass
class Box:
    lower: np.ndarray
    upper: np.ndarray
    margin: float

    def contains(self, other):
        margin = self.margin + other.margin
        return np.all(other.lower > self.lower + margin) and np.all(other.upper < self.upper - margin)

    def disjoint(self, other):
        margin = self.margin + other.margin
        return np.any(self.upper + margin < other.lower) or np.any(other.upper + margin < self.lower)


def _bounds(points, matrix):
    """Enclose the supported footprint and allow for float32 transform error."""
    if not np.isfinite(points).all() or not np.isfinite(matrix).all():
        raise ConversionError('Nested absorption geometry must be finite.')
    terms = points[:, None, :] * matrix[:3, :3][None, :, :]
    offsets = matrix[:3, 3]
    world = terms.sum(axis=2) + offsets
    bound = np.abs(terms).sum(axis=2) + np.abs(offsets)
    if bound.max() > np.finfo(np.float32).max:
        raise ConversionError('Nested absorption geometry exceeds the float32 coordinate range.')
    margin = float(max(1., bound.max()) * (32 * np.finfo(np.float32).eps))
    return Box(world.min(axis=0), world.max(axis=0), margin)


def _matrix(transform):
    matrix = np.asarray(transform.matrix, dtype=np.float64)
    if not np.array_equal(matrix[3], [0., 0., 0., 1.]):
        raise ConversionError('Nested absorption requires affine spatial transforms.')
    return matrix


def _box(mesh, transform):
    """Prove all six rectangle sides from the packed mesh's actual triangles."""
    if mesh.face_count() != 12 or mesh.position_count() != 8 or transform is None:
        raise ConversionError('Nested absorption requires a single 8-vertex, 12-triangle box.')
    points = np.asarray(mesh.positions(), dtype=np.float64).reshape(8, 3)
    triangles = np.asarray(mesh.geometric_faces()).reshape(12, 3)
    matrix = _matrix(transform)
    linear = matrix[:3, :3]
    if not np.array_equal(linear, np.diag(linear.diagonal())) or np.any(linear.diagonal() <= 0):
        raise ConversionError('Nested absorption requires positive axis-aligned mesh transforms.')

    bounds = _bounds(points, matrix)
    if np.any(bounds.upper - bounds.lower <= 2 * bounds.margin):
        raise ConversionError('Nested absorption box has insufficient width.')
    lower, upper = points.min(axis=0), points.max(axis=0)
    vertex_bits = points == upper
    if not np.all((points == lower) | vertex_bits) or len(np.unique(vertex_bits, axis=0)) != 8:
        raise ConversionError('Nested absorption positions must be the eight corners of a box.')

    sides = {}
    for indices in triangles:
        corners = vertex_bits[indices]
        fixed = np.flatnonzero(np.all(corners == corners[0], axis=0))
        if len(fixed) != 1 or len(set(indices)) != 3:
            raise ConversionError('Every nested absorption triangle must bound exactly one box side.')
        axis = fixed[0]
        high = corners[0, axis]
        a, b, c = corners.astype(int)
        normal = np.cross(b - a, c - a)
        if normal[axis] != (1 if high else -1):
            raise ConversionError('Nested absorption triangles must face outward.')
        sides.setdefault((axis, high), []).append(set(indices))
    for side in product(range(3), (False, True)):
        faces = sides.get(side, ())
        if len(faces) != 2 or len(faces[0] & faces[1]) != 2:
            raise ConversionError('Every nested absorption box side must have two distinct triangles.')
        a, b = vertex_bits[list(faces[0] & faces[1])]
        if np.count_nonzero(a != b) != 2:
            raise ConversionError('The two triangles on a nested absorption box side must share its diagonal.')
    return bounds


def _sensor_start(params):
    import mitsuba as mi

    if (params['type'] != 'orthographic' or 'aperture_radius' in params or
            isinstance(params['to_world'], mi.AnimatedTransform4f)):
        raise ConversionError('Nested absorption requires a static orthographic sensor without depth of field.')
    film = params['film']
    aspect = film['width'] / film['height'] * params.get('pixel_aspect_ratio', 1.)
    if not np.isfinite(aspect) or aspect <= 0.:
        raise ConversionError('Nested absorption requires a valid film aspect ratio.')
    # The uncropped film encloses any supported crop. Its corner rays
    # start on the sensor's near plane.
    corners = np.array([(x, y / aspect, params['near_clip'])
                        for x, y in product((-1., 1.), repeat=2)])
    return _bounds(corners, _matrix(params['to_world']))


@dataclass
class Boundary:
    bounds: Box
    coefficients: np.ndarray
    entry: dict


class NestedAbsorption:
    def __init__(self, *, allow_scattering=False):
        self.allow_scattering = allow_scattering
        self.materials = {}
        self.boundaries = []
        self.sensors = []

    def coefficients(self, terms, *, world=False):
        absorption, scattering, _, emission = terms
        if not self.allow_scattering and (scattering.any() or emission.any()):
            raise ConversionError('Nested absorption cannot combine scattering or emitting volumes.')
        if emission.any() or (world and scattering.any()):
            raise ConversionError('Nested box scattering cannot combine volume emission or a scattering world.')
        return np.stack((absorption, scattering))

    def collect(self, coeff, entry, mesh):
        bounds = _box(mesh, entry.get('to_world'))
        self.boundaries.append(Boundary(bounds, coeff, entry))

    def finalize(self, world_medium, make_medium):
        if not self.sensors:
            raise ConversionError('Nested absorption requires an exported camera.')
        # A box with smaller side lengths than all enclosing boxes sorts
        # later when sorted by descent on any one of those lengths.
        boundaries = sorted(self.boundaries, key=lambda b: b.bounds.lower[0] - b.bounds.upper[0])
        regions = []
        for child in boundaries:
            outside, total = world_medium, child.coefficients
            for parent, combined, inside in regions:
                if parent.bounds.contains(child.bounds):
                    outside, total = inside, combined + child.coefficients
                elif not parent.bounds.disjoint(child.bounds):
                    raise ConversionError('Nested absorption boundaries must be strictly nested or separated.')
            inside = make_medium(total)
            child.entry['interior'] = inside
            if outside is not None:
                child.entry['exterior'] = outside.copy()
            regions.append((child, total, inside))
        for sensor in self.sensors:
            start = _sensor_start(sensor)
            medium = world_medium
            for region, _, inside in regions:
                if region.bounds.contains(start):
                    medium = inside
                elif not region.bounds.disjoint(start):
                    raise ConversionError('Nested absorption sensor near plane may cross a medium boundary.')
            if medium is not None:
                sensor['medium'] = medium.copy()
