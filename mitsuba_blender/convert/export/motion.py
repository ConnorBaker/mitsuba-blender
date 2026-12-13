"""Sample the evaluated graph at Cycles shutter times.

A graph update invalidates evaluated datablocks and instance iterators.
Between updates keep only copied matrices, primitive values and signatures.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import blake2b
import math

import numpy as np


def shutter_table(mapping):
    """Cycles' 257 curve samples, 255-bin CDF and 256 inverse quantiles."""
    mapping.initialize()
    curve = mapping.curves[0]
    values = np.array([mapping.evaluate(curve, i / 256) for i in range(257)],
                      dtype=np.float32)
    x = np.arange(255, dtype=np.float32) / 254 * len(values) - 1
    i = x.astype(np.int32)
    f = x - i.astype(np.float32)
    # In Cycles shutter_curve_eval, index -1 (x=0 before scaling)
    # compares as unsigned to size_t and falls through to the last value.
    weights = values[i] * (1 - f) + values[np.minimum(i + 1, 256)] * f
    cdf = np.zeros(256, dtype=np.float32)
    np.cumsum(np.abs(weights), out=cdf[1:])
    if not np.isfinite(cdf[-1]):
        raise ValueError('Invalid shutter curve.')
    # An all-zero curve has a degenerate final bin in Cycles.
    if cdf[-1] > 0:
        cdf *= np.float32(1) / cdf[-1]
    cdf[-1] = 1
    x = (np.arange(256, dtype=np.float32) + 0.5) / 256
    i = np.searchsorted(cdf, x, side='right') - 1
    f = (x - cdf[i]) / (cdf[i + 1] - cdf[i])
    return (i.astype(np.float32) + f) / 256


def shutter_settings(scene):
    render = scene.render
    duration = render.motion_blur_shutter
    start = {'START': 0.0, 'CENTER': -0.5, 'END': -1.0}[render.motion_blur_position]
    seconds = duration * render.fps_base / render.fps
    table = shutter_table(render.motion_blur_shutter_curve)
    settings = {
        'shutter_open': start * seconds,
        'shutter_close': (start + 1) * seconds,
        'shutter_table': ','.join(format(float(v), '.9g') for v in table),
    }
    cycles = getattr(scene, 'cycles', None)
    if getattr(cycles, 'rolling_shutter_type', 'NONE') == 'TOP':
        settings.update(rolling_shutter_type='top',
                        rolling_shutter_duration=cycles.rolling_shutter_duration,
                        rolling_shutter_discrete=True)
    return settings, (start + 0.5) * duration


class UnsupportedMotion(Exception):
    """The evaluated shutter samples cannot share a rigid prototype."""


def _key(instance):
    uid = instance.object.original.session_uid
    if not instance.is_instance:
        return uid, None, ()
    return (uid, instance.parent.original.session_uid,
            tuple(instance.persistent_id))


def _steps(instance):
    # Cycles' RNA properties can be changed without tagging the object
    # for evaluation. Read those switches from the source datablocks.
    # The shutter poses and deformation signatures still use the graph.
    owners = [instance.object.original]
    if instance.is_instance:
        owners.append(instance.parent.original)
    settings = [getattr(obj, 'cycles', None) for obj in owners]
    if not all(getattr(s, 'use_motion_blur', True) for s in settings):
        return 0, False
    # Number of intervals. Cycles samples the center and both endpoints.
    level = max(getattr(s, 'motion_steps', 1) for s in settings)
    deform = all(getattr(s, 'use_deform_motion', True) for s in settings)
    return 2 ** min(7, max(1, level)), deform


def _mesh_signature(mesh):
    from .mesh import read_attribute
    if mesh.attributes.get('velocity') is not None:
        raise UnsupportedMotion(f'Mesh "{mesh.name}" uses a velocity attribute.')
    digest = blake2b(digest_size=16)
    # Inspect in object space. A translating or rotating rigid object
    # changes matrix_world but does not change the packed vertex buffer.
    for name, prop, dtype, size, legacy in (
            ('position', 'vector', np.float32, 3 * len(mesh.vertices),
             (mesh.vertices, 'co')),
            ('.corner_vert', 'value', np.int32, len(mesh.loops),
             (mesh.loops, 'vertex_index'))):
        if size:
            digest.update(read_attribute(mesh, name, prop, dtype, size, legacy))
    return len(mesh.vertices), len(mesh.polygons), len(mesh.loops), digest.digest()


def _signature(obj, deform, cache):
    if obj.type == 'CAMERA':
        data = obj.data
        dof = data.dof
        panorama = None
        if data.type == 'PANO':
            from .camera import panorama_signature
            panorama = panorama_signature(data)
        return (data.type, panorama, data.ortho_scale, data.sensor_fit,
                data.sensor_width, data.sensor_height, data.shift_x, data.shift_y,
                data.clip_start, data.clip_end, dof.use_dof, dof.focus_distance,
                dof.aperture_fstop, dof.aperture_blades, dof.aperture_ratio,
                dof.aperture_rotation)
    if not deform:
        return None
    if obj.type == 'MESH':
        key = obj.data.as_pointer()
        if key not in cache:
            cache[key] = _mesh_signature(obj.data)
        return cache[key]
    mesh = obj.to_mesh()
    try:
        return _mesh_signature(mesh)
    finally:
        obj.to_mesh_clear()


@dataclass
class _Track:
    steps: int
    deform: bool
    signature: object
    matrices: dict
    projection: dict


def _sample_tracks(instances, set_frame, center, width, layer):
    tracks = {}
    cache = {}
    fractions = set()
    for instance in instances():
        key = _key(instance)
        obj = instance.object
        if key in tracks:
            raise UnsupportedMotion(f'Instance identifier is ambiguous for "{obj.name}".')
        steps, deform = _steps(instance)
        if steps and obj.type != 'CAMERA' and layer.use_strand and any(
                p.settings.type == 'HAIR' and p.settings.render_type == 'PATH'
                for p in obj.particle_systems):
            raise UnsupportedMotion(f'Particle hair on "{obj.name}" can deform.')
        signature = _signature(obj, deform, cache) if steps else None
        projection = {}
        if obj.type == 'CAMERA' and obj.data.type == 'PERSP':
            projection[0.5] = obj.data.lens
        tracks[key] = _Track(steps, deform, signature,
                             {0.5: instance.matrix_world.copy()}, projection)
        if steps:
            fractions.update(i / steps for i in range(steps + 1))

    for fraction in sorted(fractions - {0.5}):
        set_frame(center + (fraction - 0.5) * width)
        seen = set()
        cache.clear()
        for instance in instances():
            key = _key(instance)
            obj = instance.object
            if key in seen or key not in tracks:
                raise UnsupportedMotion(f'Instance membership changes for "{obj.name}".')
            seen.add(key)
            track = tracks[key]
            if not track.steps or not (fraction * track.steps).is_integer():
                continue
            if _signature(obj, track.deform, cache) != track.signature:
                reason = 'projection changes' if obj.type == 'CAMERA' else 'deforms'
                raise UnsupportedMotion(f'Object "{obj.name}" {reason} during exposure.')
            track.matrices[fraction] = instance.matrix_world.copy()
            if track.projection and fraction in (0, 1):
                track.projection[fraction] = obj.data.lens
        if seen != tracks.keys():
            raise UnsupportedMotion('An object disappears during exposure.')
    return tracks


@dataclass
class Motion:
    shutter: dict
    tracks: dict

    def camera_settings(self, instance):
        settings = dict(self.shutter)
        track = self.tracks.get(_key(instance))
        if track is not None and len(track.projection) == 3:
            lens = track.projection
            if lens[0] != lens[0.5] or lens[1] != lens[0.5]:
                settings.update(projection_scale_open=lens[0.5] / lens[0],
                                projection_scale_close=lens[0.5] / lens[1])
        return settings

    def transform(self, ctx, instance, convert=None):
        """Build one animated transform, or leave a constant pose unchanged."""
        import mitsuba as mi
        track = self.tracks.get(_key(instance))
        if track is None:
            return None
        poses = track.matrices
        if all(m == poses[0.5] for m in poses.values()):
            return None
        start = self.shutter['shutter_open']
        width = self.shutter['shutter_close'] - start
        try:
            return mi.AnimatedTransform4f({
                start + f * width: ctx.transform_matrix(convert(m) if convert else m)
                for f, m in sorted(poses.items())
            })
        except RuntimeError as exc:
            ctx.scene_loss('motion_blur_dropped',
                f'Cannot animate "{instance.object.name}": {exc}. '
                'Using the mid-exposure pose.')
            return None


@contextmanager
def sample_motion(ctx, depsgraph, engine, instances):
    """Evaluate at shutter center for conversion and restore on every exit."""
    scene = depsgraph.scene
    render = scene.render
    width = render.motion_blur_shutter
    layer = depsgraph.view_layer
    if not (render.use_motion_blur and layer.use_motion_blur and width > 0):
        yield
        return
    shutter, delta = shutter_settings(scene)
    original = scene.frame_current + scene.frame_subframe
    center = original + delta

    def set_frame(time):
        if scene.frame_current + scene.frame_subframe == time:
            return
        frame = math.floor(time)
        if engine is None:
            scene.frame_set(frame, subframe=time - frame)
        else:
            engine.frame_set(frame, time - frame)
        if abs(scene.frame_current + scene.frame_subframe - time) > 1e-5:
            raise ValueError(f'Blender could not evaluate shutter frame {time:g}.')

    try:
        set_frame(center)
        try:
            tracks = _sample_tracks(instances, set_frame, center, width, layer)
        except UnsupportedMotion as exc:
            ctx.scene_loss('motion_blur_dropped',
                           f'{exc} Using a static mid-exposure scene.')
            tracks = {}
        set_frame(center)
        ctx.motion = Motion(shutter, tracks)
        yield
    finally:
        ctx.motion = None
        ctx.material_override = None
        set_frame(original)
