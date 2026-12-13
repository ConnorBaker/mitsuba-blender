"""Static object and camera values used while binding Cycles surface graphs."""

from contextlib import contextmanager
from hashlib import blake2s
from struct import pack, unpack

from mathutils import Matrix

from .. import ConversionError

_MASK = (1 << 32) - 1


def _name_random(name):
    """Cycles blender/object.cpp and util/hash.h, hash_uint2(hash_string(name), 0)."""
    # Blender and Cycles on Linux x86 use signed char for the UTF-8 name.
    h = 0
    for byte in name.encode('utf8'):
        h = (37 * h + (byte if byte < 128 else byte - 256)) & _MASK
    seed = 0xdeadbeef + 8 + 13
    lanes = [(seed + h) & _MASK, seed, seed]
    for i, s in enumerate((14, 11, 25, 16, 4, 14, 24)):
        j = (i + 2) % 3
        v = lanes[j - 1]
        lanes[j] = ((lanes[j] ^ v) - ((v << s) | (v >> (32 - s)))) & _MASK
    return lanes[2]


def _random(instance):
    obj = instance.object
    raw = (instance.random_id & _MASK) if instance.is_instance else _name_random(obj.name)
    # scene/object.cpp converts the integer to float before multiplying by
    # the rounded reciprocal of UINT_MAX. Blender RNA returns signed int.
    return unpack('<f', pack('<f', raw * 2.**-32))[0]


def _moving(ctx, instance):
    if ctx.motion is None:
        return False
    from .motion import _key
    track = ctx.motion.tracks.get(_key(instance))
    return track is not None and any(m != track.matrices[.5] for m in track.matrices.values())


def _scaled_tangent(ctx, obj, matrix, moving):
    """A rigid or uniformly scaled mesh can keep its ordinary shading frame."""
    if (not ctx.use_cycles_surface or not ctx.blender_triangulation or moving
            or obj.type != 'MESH' or not any(layer.active_render for layer in obj.data.uv_layers)):
        return False
    metric = matrix.transposed() @ matrix
    scale = max(metric[i][i] for i in range(3))
    deviation = max(abs(metric[i][j] - (scale if i == j else 0.))
                    for i in range(3) for j in range(3))
    if deviation <= 2e-6 * scale:
        return False
    from .materials import fields
    if not fields.available('blender_named_tangent'):
        return False
    # A generic displace shape computes its frame on the moved surface.
    # Never replace it with a tangent chart from the original positions.
    from .final_mesh import _displacement
    materials = ([ctx.material_override] if ctx.material_override is not None else
                 [slot.material for slot in obj.material_slots])
    return not any(_displacement(mat) in ('DISPLACEMENT', 'BOTH') for mat in materials)


def _requirements(tree, seen):
    if tree is None or tree.as_pointer() in seen:
        return
    seen.add(tree.as_pointer())
    for node in tree.nodes:
        if node.type == 'GROUP':
            yield from _requirements(node.node_tree, seen)
        elif node.type == 'NORMAL_MAP' and any(socket.is_linked for socket in node.outputs):
            if node.space in ('OBJECT', 'BLENDER_OBJECT'):
                yield 'Matrix'
            elif node.space == 'TANGENT':
                yield 'Tangent' if node.uv_map else 'Scaled Tangent'
        elif node.type == 'TEX_COORD' and node.outputs['Normal'].is_linked:
            yield 'Matrix'
        elif node.type == 'OBJECT_INFO':
            for socket in node.outputs:
                if socket.is_linked and socket.name != 'Material Index':
                    yield socket.name
        elif (node.type == 'VECT_TRANSFORM' or node.bl_idname == 'ShaderNodeVectorTransform'):
            if 'OBJECT' in (node.convert_from, node.convert_to) and node.convert_from != node.convert_to:
                yield 'Matrix'


class Bindings:
    """Only live within one scene conversion, never store an evaluated object between passes."""

    def __init__(self):
        self.dependencies = {}
        self.cameras = []
        self.window = None
        self.obj = None
        self.material_index = None

    def record_camera(self, ctx, instance, projection=None):
        # Cycles blender_camera_matrix() clears scale by normalizing each
        # basis column after choosing the camera convention, before film fit.
        camera = instance.object.data
        if _moving(ctx, instance) or camera.type not in ('PERSP', 'ORTHO', 'PANO'):
            self.cameras.append(None)
            return
        if camera.type == 'PANO':
            if camera.panorama_type == 'MIRRORBALL':
                axes = Matrix(((1, 0, 0), (0, 0, 1), (0, 1, 0)))
            else:
                axes = Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0)))
        else:
            axes = Matrix.Diagonal((1., 1., -1.))
        frame = instance.matrix_world @ axes.to_4x4()
        frame.normalize()
        self.cameras.append(frame)
        self.window = projection

    @contextmanager
    def object_scope(self, ctx, instance):
        obj = instance.object
        matrix = instance.matrix_world.copy()
        moving = _moving(ctx, instance)
        linear = matrix.to_3x3()
        tangent = tuple(x for row in linear for x in row)
        self.obj = {
            'Matrix': matrix, 'Location': tuple(matrix.translation),
            'Color': tuple(obj.color[:3]), 'Alpha': float(obj.color[3]),
            'Object Index': float(obj.pass_index), 'Random': _random(instance),
            'Moving': moving, 'Tangent': tangent,
            'Scaled Tangent': tangent if _scaled_tangent(ctx, obj, linear, moving) else None,
        }
        try:
            yield
        finally:
            self.obj = None

    def suffix(self, material):
        if self.obj is None:
            return ''
        uid = material.original.session_uid
        if uid not in self.dependencies:
            self.dependencies[uid] = sorted(set(_requirements(material.node_tree, set())))
        fields = [name for name in self.dependencies[uid] if self.obj[name] is not None]
        if not fields:
            return ''
        # Share a BSDF when its inputs agree. Never use RNA pointer values
        # or runtime session IDs to name resources in serialized files.
        h = blake2s(digest_size=16)
        for name in fields:
            value = self.obj[name]
            if name == 'Matrix':
                values = [x for row in value for x in row]
            else:
                values = value if isinstance(value, tuple) else (value,)
            h.update(pack(f'<{len(values)}f', *values))
        h.update(bytes([self.obj['Moving']]))
        return '-placed-' + h.hexdigest()

    def info(self, name):
        if self.obj is None:
            raise ConversionError('Object Info requires an evaluated geometry placement.')
        if name == 'Material Index' and self.material_index is not None:
            return self.material_index
        if name == 'Location' and self.obj['Moving']:
            raise ConversionError('Object Info Location varies over the shutter.')
        if name in ('Location', 'Color', 'Alpha', 'Object Index', 'Random'):
            return self.obj[name]
        raise ConversionError(f'Object Info cannot resolve output {name!r}.')

    def frame(self, space):
        if space == 'WORLD':
            return Matrix.Identity(4)
        if space == 'OBJECT' and self.obj is not None and not self.obj['Moving']:
            return self.obj['Matrix']
        if space == 'CAMERA' and len(self.cameras) == 1 and self.cameras[0] is not None:
            return self.cameras[0]
        raise ConversionError(f'Coordinates in {space!r} space require one static placement.')


@contextmanager
def material_scope(ctx, material):
    state = getattr(ctx, 'bindings', None)
    if state is None:
        yield
        return
    previous = state.material_index
    state.material_index = float(material.pass_index)
    try:
        yield
    finally:
        state.material_index = previous
