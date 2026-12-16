"""Write static Blender POLY strands using the round linear curve contract."""

import bpy
import numpy as np

from . import placement_holdout, pointcloud
from .mesh import material_refs, read_attribute
from .ribbons import _uniform_scale

# Blender DNA_curves_types.h. Missing curve_type is Catmull-Rom.
_CURVE_TYPE_POLY = 1
_DEFAULT_RADIUS = 0.005


class UnsupportedNativeCurves(ValueError):
    """The native strand needs behavior beyond static round linear segments."""


def _segments(data, transform):
    sizes = np.array([curve.points_length for curve in data.curves], dtype=np.int64)
    if np.any(sizes < 2):
        raise UnsupportedNativeCurves('Each strand must have at least two control points.')
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    count = len(data.points)
    if offsets[-1] != count or count > np.iinfo(np.int32).max:
        raise UnsupportedNativeCurves('Invalid packed curve index range.')

    topology = read_attribute(data, 'curve_type', 'value', np.int8, len(sizes))
    if topology is None or not np.all(topology == _CURVE_TYPE_POLY):
        raise UnsupportedNativeCurves('Only all-POLY topology uses the supported linear interpolation.')
    closed = read_attribute(data, 'cyclic', 'value', np.bool_, len(sizes))
    if closed is not None and closed.any():
        raise UnsupportedNativeCurves('Cyclic strands need a separate connectivity contract.')

    pos = read_attribute(data, 'position', 'vector', np.float32, count * 3).reshape(count, 3)
    radii = read_attribute(data, 'radius', 'value', np.float32, count)
    if radii is None:
        radii = np.full(count, _DEFAULT_RADIUS, dtype=np.float32)
    scale = _uniform_scale(transform)
    if scale is None:
        raise UnsupportedNativeCurves('Round curve packing requires a uniform scale without shear.')

    matrix = np.asarray(transform, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        world = (pos @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)
        widths = (radii.astype(np.float64) * scale).astype(np.float32)
    if not np.isfinite(world).all() or not np.isfinite(widths).all() or np.any(widths <= 0):
        raise UnsupportedNativeCurves('The positions and radii must be finite with strictly positive radii.')

    # Excluding the seams between distinct strands, every packed segment
    # must have a distinct endpoint and a constant radius.
    within = np.ones(count - 1, dtype=np.bool_)
    within[offsets[1:-1] - 1] = False
    if np.any(np.all(world[1:] == world[:-1], axis=1) & within):
        raise UnsupportedNativeCurves('A segment collapses after float32 placement.')
    if np.any((radii[1:] != radii[:-1]) & within):
        raise UnsupportedNativeCurves('Tapered strands need a separate shading check.')

    points = np.empty((count, 4), dtype='<f4')
    points[:, :3] = world
    points[:, 3] = widths
    return points, offsets.astype('<u4')


def export_native_poly_curves(ctx, instance):
    import mitsuba as mi

    obj = instance.object
    layer = ctx.deg.view_layer
    if instance.is_instance:
        raise UnsupportedNativeCurves('Instanced native strands have not been validated.')
    if ctx.motion is not None:
        raise UnsupportedNativeCurves('Native strand motion blur is unsupported.')
    if ctx.deg.mode != 'RENDER' and obj.original.modifiers:
        raise UnsupportedNativeCurves('Native strand modifiers require the render dependency graph.')
    if (placement_holdout(obj, layer) or obj.is_shadow_catcher
            or obj.original.indirect_only_get(view_layer=layer)
            or not all(getattr(obj, flag, True) for flag in pointcloud.RAY_FLAGS)):
        raise UnsupportedNativeCurves('Native strand ray visibility and matte overrides are unsupported.')
    if mi.PluginManager.instance().plugin_type('linearcurve') != mi.ObjectType.Shape:
        raise UnsupportedNativeCurves('This renderer has no round linear curve shape.')

    points, offsets = _segments(obj.data, ctx.axis_mat @ instance.matrix_world)
    try:
        material = pointcloud._material(ctx, obj)
    except pointcloud.UnsupportedPointCloud as exc:
        raise UnsupportedNativeCurves(
            'Assign a directly connected smooth Diffuse BSDF without external material overrides.') from exc
    bsdf, emitter = material_refs(ctx, material)
    if emitter is not None:
        raise UnsupportedNativeCurves('Native strand emission is unsupported.')

    name = bpy.path.clean_name(obj.name_full)
    entry = {
        'type': 'linearcurve',
        'filename': ctx.curves_filename(),
        'index': ctx.add_packed_curves(name, points, offsets),
        'bsdf': ctx.create_ref(bsdf),
    }
    ctx.data_add(entry, name=f'native-curves-{name}' if ctx.export_ids else None)
