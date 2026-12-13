"""OpenVDB lattice and coefficient arithmetic, independent of the scene graph."""

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class Source:
    attribute: str
    color: np.ndarray
    temperature: float = 0.
    blackbody: float = 0.
    rgb: bool = False

    @property
    def channels(self):
        colored = self.rgb or self.blackbody or np.any(self.color != self.color[0])
        return 3 if colored else 1


@dataclass
class Grid:
    density: str
    cubic: bool = False
    density_rgb: bool = False
    color: str = ''
    sources: list = field(default_factory=list)
    linked_temperatures: set[str] = field(default_factory=set)
    closures: int = 0
    absorption: list[Source] = field(default_factory=list)
    scattering: list[Source] = field(default_factory=list)

    def add(self, a, s):
        if a.color.any() or s.color.any():
            self.closures += 1
        if a.color.any():
            self.absorption.append(a)
        if s.color.any():
            self.scattering.append(s)

    def share_density(self):
        """Use one density and a constant albedo whenever they factor exactly."""
        fields = {(term.attribute, term.rgb) for term in self.absorption + self.scattering}
        if len(fields) == 1:
            self.density, self.density_rgb = fields.pop()
            self.absorption.clear()
            self.scattering.clear()

    def check_temperatures(self):
        # ShaderGraph::optimize_volume_output disables stochastic sampling
        # on shared Attribute nodes when any use is nonlinear. A different
        # sampling rule would move T^4 to the other side of the filter.
        others = {s.attribute for s in self.sources if not s.blackbody}
        others.update(t.attribute for t in self.absorption + self.scattering)
        if self.linked_temperatures.intersection(others):
            raise ValueError('A linked OpenVDB temperature needs a dedicated scalar field.')

    @property
    def coefficients(self):
        if self.absorption or self.scattering:
            return self.absorption, self.scattering
        return None

    def attributes(self, scale):
        fields = {}

        def require(name, rgb):
            channels = 3 if rgb else 1
            if fields.setdefault(name, channels) != channels:
                raise ValueError('A volume attribute cannot supply both scalar and RGB data.')

        if self.coefficients:
            for source in self.absorption + self.scattering:
                require(source.attribute, source.rgb)
        elif scale:
            require(self.density, self.density_rgb)
        for s in self.sources:
            require(s.attribute, s.rgb)
        if self.color:
            require(self.color, True)
        return fields


def lattice(data, cubic, budget, bounds):
    """Return one affine transform and exact integer placements, in z,y,x order.

    The reader returns both the original sample storage and the clipped
    topology. Only the topology sets the boundary. Crop the stored fields
    in place to that shared domain, retaining inactive values within it.
    """
    origin = basis = lower = upper = None
    offsets = {}
    for name, (values, unit) in data.items():
        size = np.array(values.shape[2::-1], dtype=np.int64)
        if not np.isfinite(unit).all():
            raise ValueError(f'{name}: nonfinite OpenVDB transform.')
        if origin is None:
            origin = unit[:3, 3]
            basis = unit[:3, :3] / size
        try:
            delta = np.linalg.solve(basis, unit[:3, 3] - origin)
            span = np.linalg.solve(basis, unit[:3, :3])
        except np.linalg.LinAlgError as exc:
            raise ValueError(f'{name}: singular OpenVDB transform.') from exc
        if (not np.allclose(span, np.diag(size), rtol=0, atol=1e-6)
                or not np.allclose(delta, delta.round(), rtol=0, atol=1e-6)):
            raise ValueError(f'{name}: expected OpenVDB fields on the same voxel lattice.')
        if np.max(np.abs(delta)) > budget:
            raise ValueError('OpenVDB field union exceeds the dense voxel budget.')
        start = delta.round().astype(np.int64)
        offsets[name] = start, start + size
        if bounds[name] is None:
            continue
        active = np.asarray(bounds[name])
        if (active.shape != (2, 3) or active.dtype.kind not in 'iu'
                or np.any(active[0] < 1) or np.any(active[1] >= size)
                or np.any(active[0] >= active[1])):
            raise ValueError(f'{name}: invalid OpenVDB topology bounds.')
        lo, hi = start + active
        lower = lo if lower is None else np.minimum(lower, lo)
        upper = hi if upper is None else np.maximum(upper, hi)
    if not offsets:
        raise ValueError('An OpenVDB medium needs at least one scalar field.')
    if lower is None:
        return None, None, {}
    halo = 2 if cubic else 1
    lower = lower - halo
    size = upper + halo - lower
    shape = tuple(map(int, size[::-1]))
    if math.prod(shape) > budget:
        raise ValueError('OpenVDB field union exceeds the dense voxel budget.')
    unit = np.eye(4)
    unit[:3, :3] = basis * size
    unit[:3, 3] = origin + basis @ lower
    def slices(lo, hi):
        return tuple(slice(int(x), int(y)) for x, y in zip(lo[::-1], hi[::-1]))

    regions = {}
    for name, (a, b) in offsets.items():
        lo, hi = np.clip(np.array([a, b]) - lower, 0, size)
        src = np.clip(lower - a + lo, 0, b - a)
        values, matrix = data[name]
        data[name] = values[slices(src, src + hi - lo)], matrix
        regions[name] = slices(lo, hi)
    return unit, shape, regions


def _radiance(t, source, fit, rec709_to_scene):
    # Cycles 5.3 kernel/svm/closure.h::svm_node_principled_volume applies
    # the nonlinear blackbody fit to ONE stochastically selected voxel.
    # Its mean is a filter of these radiances. Computing T^4 after filtering
    # temperatures would introduce a systematic cold bias at flame edges.
    temperature = np.maximum(0., t.astype(np.float64) * source.temperature)
    k = temperature.clip(800., 12000.)
    i = np.searchsorted(fit.BLACKBODY_KNOTS, k, side='right')

    def rg(table):
        a, b, c = np.moveaxis(np.asarray(table)[i], -1, 0)
        return a / k + b * k + c

    a, b, c, d = np.moveaxis(np.asarray(fit.BLACKBODY_TABLE_B)[i], -1, 0)
    raw = np.stack([rg(fit.BLACKBODY_TABLE_R), rg(fit.BLACKBODY_TABLE_G),
                    ((a * k + b) * k + c) * k + d], axis=-1)
    raw[temperature < 800.] = fit.BLACKBODY_BELOW
    raw[temperature >= 12000.] = fit.BLACKBODY_ABOVE
    # The volume closure retains signed out-of-gamut channels. Unlike
    # the surface Blackbody node it has no max(0, rgb) conversion.
    color = (raw @ rec709_to_scene.T) * source.color
    intensity = np.maximum(0., 1. + (temperature ** 4 - 1.) * source.blackbody)
    return color * ((5.670373e-14 / math.pi) * intensity)[..., None]


def coefficient_channels(terms):
    return max((term.channels for term in terms), default=1)


def coefficient_grids(pair, data, shape, regions):
    """Normalize independent absorption and scattering with one physical scale."""
    grids = {}
    for name, terms in zip(('sigma_a', 'sigma_s'), pair):
        channels = coefficient_channels(terms)
        array = np.zeros((*shape, channels), dtype=np.float32)
        for term in terms:
            field = data[term.attribute][0]
            gain = np.asarray(term.color[:channels], dtype=np.float32)
            array[regions[term.attribute]] += field * gain
        grids[name] = array
    return _normalize_coefficients(grids)


def _normalize_coefficients(grids):
    scale = max(float(grid.max()) for grid in grids.values())
    if scale:
        for grid in grids.values():
            grid /= scale
    return grids, scale


def _with_offset(values, gain, offset):
    """Apply a linear RGB transform without expanding neutral scalar fields."""
    gain = np.broadcast_to(gain, (3,))
    color = np.any(gain != gain[0]) or np.any(offset != offset[0])
    channels = 3 if color else values.shape[-1]
    result = np.empty((*values.shape[:-1], channels), dtype=np.float32)
    np.multiply(values, gain[:channels].astype(np.float32), out=result)
    result += offset[:channels].astype(np.float32)
    return result


def add_world(grids, scale, emission, peak, absorption, scattering, source):
    """Add world terms *after* the object-space to world-space density correction.

    Trilinear and cubic filters preserve constants. A product of two
    filtered inputs is nonlinear and cannot be baked into these grids.
    """
    if 'sigma_a' in grids:
        a = _with_offset(grids['sigma_a'], scale, absorption)
        s = _with_offset(grids['sigma_s'], scale, scattering)
        local_scatter = bool(grids['sigma_s'].any())
    else:
        density, albedo = grids['sigma_t'], grids['albedo']
        if albedo.ndim != 1:
            raise ValueError('World extinction with spatial OpenVDB albedo requires a product of fields.')
        a = _with_offset(density, scale * (1. - albedo), absorption)
        s = _with_offset(density, scale * albedo, scattering)
        local_scatter = bool(scale and albedo.any())
    grids, scale = _normalize_coefficients({'sigma_a': a, 'sigma_s': s})
    if source.any():
        if emission is None:
            peak = float(np.max(np.abs(source)))
            emission = source / peak
        else:
            emission = _with_offset(emission, peak, source)
            peak = max(float(emission.max()), -float(emission.min()))
            if peak:
                emission /= peak
            else:
                emission = None
    return grids, scale, emission, peak, local_scatter


def emission_grid(sources, data, shape, regions, fit=None, rec709_to_scene=None):
    """Sum independently sourced emission in physical units before normalization."""
    if not sources:
        return None, 0.
    result = np.zeros((*shape, max(s.channels for s in sources)), dtype=np.float32)
    for source in sources:
        values, _ = data[source.attribute]
        if not values.size:
            continue
        target = result[regions[source.attribute]]
        if not source.blackbody:
            tint = np.asarray(source.color[:result.shape[-1]], np.float32)
            target += values * tint
            continue
        # Bound the extra storage for table indexing and temperature powers.
        rows = max(1, (128 * 1024) // values.shape[2])
        for plane, dest in zip(values, target):
            for start in range(0, len(plane), rows):
                sl = slice(start, start + rows)
                dest[sl] += _radiance(plane[sl, :, 0], source, fit, rec709_to_scene)
    peak = max(float(result.max()), -float(result.min()))
    if not math.isfinite(peak):
        raise ValueError('OpenVDB emission exceeds the supported radiance range.')
    if not peak:
        return None, 0.
    result /= peak
    return result, peak
