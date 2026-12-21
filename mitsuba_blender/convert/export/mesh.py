'''Convert evaluated Blender meshes into Mitsuba meshes.

The conversion reads the geometry into numpy arrays and builds `mitsuba.Mesh`
objects directly. Both render and XML exports write them to one shared
`.packed` container next to the XML, and each shape references its entry by
index and carries its own `to_world`.
'''
import bpy
import numpy as np

from . import check_emitter_camera_visibility, ray_visibility, sanitize_attribute_name
from . import media
from ._identity import material_id
from ._placement import material_scope
from .triangle_normals import sharp_faces, split_sharp_normals


def read_attribute(b_mesh, name, prop, dtype, size, legacy=None):
    '''Bulk-read one of Blender's generic mesh attributes.

    These memcpy straight out of Blender's contiguous storage. The legacy RNA
    collections expose the same values, but `foreach_get` walks them element
    by element and is orders of magnitude slower, so they only serve as the
    fallback `legacy=(collection, property)` for an attribute that a Blender
    release might rename. Returns None when the attribute is absent and no
    fallback was given.
    '''
    out = np.empty(size, dtype=dtype)
    attr = b_mesh.attributes.get(name)
    if attr is not None:
        attr.data.foreach_get(prop, out)
    elif legacy is not None:
        legacy[0].foreach_get(legacy[1], out)
    else:
        return None
    return out


class MeshData:
    '''Numpy snapshot of an evaluated Blender mesh, in Mitsuba conventions.

    The per-corner data stays in Blender's per-loop layout, with the faces
    indexing into it. Mitsuba reads it through that map, so the export never
    materializes a corner-aligned copy of an attribute. The geometry stays in
    object space: the shapes carry their transform as 'to_world', which
    Mitsuba bakes when the mesh is built or loaded.

    Blender's loop triangles use the same corner indices as Cycles,
    including the diagonal flip for concave quads. Disabling
    `export_ctx.blender_triangulation` sends polygon boundaries to Mitsuba
    for a faster fan split. In either case `prim_mats` holds one material
    index per primitive, and a material slot selects those primitives.
    '''

    def __init__(self, export_ctx, b_mesh, name, final=None, *, slots=()):
        self.sharp_triangles = None
        if final is not None:
            self.prim_mats = final['prim_mats']
            self.prim_count = len(self.prim_mats)
            self.all_triangles = True
            self.tri_loops = self.face_offsets = None
            self.positions = final['positions']
            # Older from_corners bindings require a writable index array.
            self.loop_vert = final['loop_vert'].copy()
            self.normals = final['normals']
            self.uvs = final.get('uvs')
            self.final_uv = final.get('uv_name')
            self.final_generated = final.get('generated')
            self.undisplaced_positions = final.get('undisplaced_positions')
            self.undisplaced_normals = final.get('undisplaced_normals')
            self.colors = []
            if self.undisplaced_positions is not None:
                self.colors.extend((
                    ('blender_base_position', self.undisplaced_positions[self.loop_vert]),
                    ('blender_base_normal', self.undisplaced_normals),
                ))
            return
        face_count = len(b_mesh.polygons)
        loop_count = len(b_mesh.loops)
        self.face_offsets = None
        self.tri_loops = None
        # Faces that already are triangles need no triangulation from either
        # side: primitive i then owns the corners 3i..3i+2
        self.all_triangles = loop_count == 3 * face_count

        # Keep the direct path for triangle-only meshes in either mode.
        split_in_blender = export_ctx.blender_triangulation \
            and not self.all_triangles
        if split_in_blender:
            b_mesh.calc_loop_triangles()
            self.prim_count = len(b_mesh.loop_triangles)
        else:
            self.prim_count = face_count
        if self.prim_count == 0:
            export_ctx.log(f'Mesh "{name}" has no faces. Skipping.', 'WARN')
            return

        materials = read_attribute(b_mesh, 'material_index', 'value',
                                   np.int32, face_count)
        if materials is not None:
            measured = getattr(export_ctx, 'measured_mesh_emissions', None)
            if measured and slots and ((measured.measures(slots[0]) and materials.min() < 0)
                                       or (measured.measures(slots[-1]) and materials.max() >= len(slots))):
                from .. import ConversionError
                raise ConversionError(f'{name}: cannot clamp face assignments onto a measured emitter.')
            # Out-of-range indices (deleted slots, imported data) would match
            # no material slot and silently drop the faces; Blender clamps
            # them when rendering, so do the same
            np.clip(materials, 0, max(len(b_mesh.materials) - 1, 0),
                    out=materials)

        if split_in_blender:
            # The primitives are Blender's triangles, and each one inherits
            # the material of the polygon it was cut from
            tri_loops = np.empty(self.prim_count * 3, dtype=np.int32)
            b_mesh.loop_triangles.foreach_get('loops', tri_loops)
            self.tri_loops = tri_loops.reshape(-1, 3)
            sharp = sharp_faces(b_mesh)
            if materials is not None or sharp is not None:
                tri_face = np.empty(self.prim_count, dtype=np.int32)
                b_mesh.loop_triangle_polygons.foreach_get('value', tri_face)
            if materials is not None:
                materials = materials[tri_face]
            if sharp is not None:
                self.sharp_triangles = sharp[tri_face]
        elif self.all_triangles and b_mesh.has_custom_normals:
            self.sharp_triangles = sharp_faces(b_mesh)
        elif not self.all_triangles:
            # Mitsuba fans the polygons, so hand it their corner ranges
            self.face_offsets = np.empty(face_count + 1, dtype=np.int32)
            b_mesh.polygons.foreach_get('loop_start',
                                        self.face_offsets[:face_count])
            self.face_offsets[face_count] = loop_count

        self.prim_mats = materials if materials is not None \
            else np.zeros(self.prim_count, dtype=np.int32)

        self.loop_vert = read_attribute(
            b_mesh, '.corner_vert', 'value', np.int32, loop_count,
            legacy=(b_mesh.loops, 'vertex_index'))
        self.positions = read_attribute(
            b_mesh, 'position', 'vector', np.float32,
            len(b_mesh.vertices) * 3,
            legacy=(b_mesh.vertices, 'co')).reshape(-1, 3)

        # Per-corner normals include the effect of smooth/sharp faces and
        # custom split normals.
        self.normals = np.empty(loop_count * 3, dtype=np.float32)
        b_mesh.corner_normals.foreach_get('vector', self.normals)
        self.normals = self.normals.reshape(-1, 3)

        self.uvs = None
        # Keep the render UVs for the implicit texture input and MikkTSpace.
        # attach_coordinates adds explicit UV maps used by each material.
        for uv_layer in b_mesh.uv_layers:
            if uv_layer.active_render:
                uvs = np.empty(loop_count * 2, dtype=np.float32)
                uv_layer.uv.foreach_get('vector', uvs)
                # Exported verbatim: the differing image row convention is
                # folded into each texture's 'to_uv', and flipping v here
                # would reverse the bitangent of the MikkTSpace frame
                self.uvs = uvs.reshape(-1, 2)
                break

        # Color attributes, converted to one RGB value per loop
        from .materials.coordinates import corner_rgb

        self.colors = [(sanitize_attribute_name(attr.name), corner_rgb(attr, self.loop_vert))
                       for attr in b_mesh.color_attributes]

    def topology(self, prim_mask):
        '''The (corner_index, face_offsets) pair describing the selected
        primitives. Both are None when the corners already march through the
        loops three at a time, which lets Mitsuba read the pools without any
        index array at all.'''
        if self.tri_loops is not None:
            tris = self.tri_loops if prim_mask is None \
                else self.tri_loops[prim_mask]
            return tris.ravel(), None
        if prim_mask is None:
            return None, self.face_offsets

        selected = np.flatnonzero(prim_mask).astype(np.int32)
        if self.all_triangles:
            return (selected[:, None] * 3
                    + np.arange(3, dtype=np.int32)).ravel(), None

        # Concatenate the corner ranges of the selected polygons, rebasing
        # the offsets onto the compacted result
        starts = self.face_offsets[selected]
        counts = self.face_offsets[selected + 1] - starts
        offsets = np.empty(len(selected) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        corners = np.arange(offsets[-1], dtype=np.int32) \
            + np.repeat(starts - offsets[:-1], counts)
        return corners, offsets


def _check_emitting_area(data, mask, matrix, name):
    """Require finite sampleable surface area after the float32 placement."""
    from .. import ConversionError
    corners, offsets = data.topology(mask)
    if offsets is not None:
        raise ConversionError(f'{name}: measured emitters require Blender triangulation.')
    transform = np.asarray(matrix, dtype=np.float32)
    triangles = corners.reshape(-1, 3)
    for start in range(0, len(triangles), 65536):
        points = data.positions[data.loop_vert[triangles[start:start + 65536]]]
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            p = points @ transform[:3, :3].T + transform[:3, 3]
            area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            area2 = np.sum(np.square(area), axis=1)
        if not np.isfinite(area2).all() or not np.all(area2 >= np.finfo(np.float32).tiny):
            raise ConversionError(f'{name}: measured mesh emission requires finite nondegenerate triangles.')


def make_mesh(mesh_data, name, prim_mask, props=None):
    '''Build a mitsuba.Mesh from a subset of the primitives of a MeshData.

    Corners that share the same vertex, normal, UV and color values are
    welded into a single Mitsuba vertex. Nothing here copies the per-corner
    data: Blender's per-loop pools are handed over as they are, and the
    topology arrays are None for a mesh whose faces are already triangles,
    which lets Mitsuba read the pools without any index array at all. Any
    'to_world' on `props` is baked by the build itself. Returns None if the
    selection contains no primitives.
    '''
    import mitsuba as mi

    if mesh_data.prim_count == 0:
        return None
    if prim_mask is not None and not prim_mask.any():
        return None
    if props is None:
        props = mi.Properties()

    split_sharp_normals(mesh_data)
    corners, face_offsets = mesh_data.topology(prim_mask)
    props.set_id(name)
    mesh = mi.Mesh(props)
    mesh.from_corners(
        positions=mesh_data.positions,
        corner_vertex=mesh_data.loop_vert,
        corner_index=corners,
        face_offsets=face_offsets,
        normals=mesh_data.normals,
        texcoords=mesh_data.uvs,
        attrs={f'vertex_{attr_name}': values
               for attr_name, values in mesh_data.colors})
    if getattr(mesh_data, 'undisplaced_positions', None) is not None:
        from .final_mesh import attach_base_chart
        attach_base_chart(mesh, mesh_data, prim_mask)
    return mesh


DEFAULT_BSDF_ID = 'default-bsdf'
# Portable fallback for renderers without the paired Cycles surface model.
DEFAULT_BSDF = {
    'type': 'twosided',
    'bsdf': {
        'type': 'diffuse',
        'reflectance': {'type': 'rgb', 'value': [0.8, 0.8, 0.8]},
    }
}

def material_refs(export_ctx, b_mat, *, opaque_film_geometry=False, has_uvs=None):
    '''Export the material if needed; return (bsdf_id, emitter_dict or None).'''
    from .materials import export_material
    from .materials.materialx import wants_opaque_film
    reflectances = getattr(export_ctx, 'measured_reflectances', None)
    if reflectances is not None and b_mat is not None and has_uvs is not None:
        reflectances.check_placement(b_mat, has_uvs)
    if wants_opaque_film(b_mat) and not opaque_film_geometry:
        from ...io.exporter.export_context import ExportLoss
        raise ExportLoss('materialx_opaque_film_geometry',
                         f'Opaque film on "{b_mat.name}" needs a verified flat mesh placement.')
    mat_id = material_id(b_mat, export_ctx)
    with material_scope(export_ctx, b_mat):
        export_material(export_ctx, b_mat, opaque_film_geometry=opaque_film_geometry)
    mixed = export_ctx.exported_mats.get(mat_id)
    if mixed is not None:
        emitter = mixed['emitter']
        if (emitter is not None and export_ctx.authored_flat_lights()
                and getattr(getattr(b_mat, 'cycles', None), 'emission_sampling', 'AUTO') == 'NONE'):
            # Keep visible emission and omit this surface from light sampling.
            emitter = dict(emitter, sampling_weight=0.)
        return mixed['bsdf'], emitter
    if export_ctx.data_get(mat_id) is None:
        return default_bsdf_id(export_ctx), None
    return mat_id, None


def default_bsdf_id(export_ctx):
    '''Return the id of the fallback material, adding it to the dict once.'''
    if export_ctx.data_get(DEFAULT_BSDF_ID) is None:
        if export_ctx.use_cycles_surface:
            # Cycles' ShaderManager::add_default connects a default
            # PrincipledBsdfNode, including its dielectric reflection.
            from .materials.openpbr import cycles_parameters
            material = {
                'type': 'blender_principled', **cycles_parameters(),
                'two_sided': True, 'multiscatter': True,
                'base_color': {'type': 'rgb', 'value': [0.8, 0.8, 0.8]},
                'eta': 1.5, 'roughness': 0.5, 'spec_ior_level': 0.5,
                'spec_tint': {'type': 'rgb', 'value': [1., 1., 1.]},
                'bump_map_correction': True,
            }
        else:
            material = dict(DEFAULT_BSDF)
        export_ctx.data_add(material, name=DEFAULT_BSDF_ID)
    return DEFAULT_BSDF_ID


class GeometryExporter:
    '''Converts each distinct combination of mesh data and materials once.
    Combinations that are rendered multiple times, including depsgraph
    instances from particles and instanced collections, become a shapegroup
    that is referenced by one Mitsuba instance per occurrence.

    The caller iterates the dependency graph twice: a counting pass over all
    mesh-like instances (count_instance), then a conversion pass
    (export_instance). Splitting the work this way avoids keeping evaluated
    object references alive across iteration steps, which Blender forbids.'''

    # Marks combinations that cannot become a shapegroup because a part
    # carries an emitter, which Mitsuba does not allow on group members
    EMITTER_FALLBACK = object()
    BUMP_FALLBACK = object()
    MESH_COMPONENT_SOURCES = frozenset({'FONT', 'META', 'SURFACE'})

    def __init__(self, export_ctx, final_meshes=None):
        from .materials.visibility import native_object_shadow_visibility

        self.export_ctx = export_ctx
        self.final_meshes = final_meshes
        self.native_shadow_visibility = native_object_shadow_visibility(export_ctx)
        self.occurrences = {}
        self.group_ids = {}
        self.fallback_counts = {}
        self._mesh_components = set()
        self._pending_conversions = {}

    def materials(self, b_object):
        # A layer override applies to the full surface, including faces
        # assigned to an empty slot and objects without any slots. Keep
        # the evaluated object and its original assignments untouched.
        override = self.export_ctx.material_override
        if override is not None:
            return (override,)
        return tuple(slot.material for slot in b_object.material_slots)

    def _uses_shape_shadow_visibility(self, obj):
        return self.native_shadow_visibility and obj.type == 'MESH'

    def _placement_shadow_visibility(self, instance):
        obj = instance.object
        if self._uses_shape_shadow_visibility(obj) and instance.is_instance:
            parent = instance.parent
            if parent is not None:
                return obj.visible_shadow and parent.visible_shadow
        return obj.visible_shadow

    def instance_key(self, deg_instance):
        b_object = deg_instance.object
        materials = tuple(material_id(mat, self.export_ctx) if mat else None
                          for mat in self.materials(b_object))
        # The visibility class ends up on the shapes of the group, so
        # objects with different flags cannot share one
        visible_shadow = self._placement_shadow_visibility(deg_instance)
        visibility = (ray_visibility(b_object, False, visible_shadow=visible_shadow),
                      ray_visibility(b_object, True, visible_shadow=visible_shadow),
                      visible_shadow)
        # Only share unmodified linked data between objects. Modifiers
        # may change their evaluated geometry independently.
        prototype = b_object.original.session_uid if b_object.modifiers else None
        # Evaluated IDs can all have session_uid == 0 in Blender 5.3.
        # Count only the same data in this graph. The pointer distinguishes
        # generated geometry without an original ID and never enters the
        # exported names. Do not keep the evaluated RNA wrapper alive.
        data = b_object.data
        identity = (data.original.session_uid, data.as_pointer())
        return (identity, prototype, materials, visibility)

    @staticmethod
    def is_prototype(deg_instance):
        """Only vertex and face instancers duplicate their children.

        A collection instance may parent ordinary visible geometry. Match
        Blender's deg_object_hide_original and use the evaluated parent so
        animated instancing follows the current frame.
        """
        parent = deg_instance.object.parent
        return (not deg_instance.is_instance and parent is not None
                and parent.instance_type in {'VERTS', 'FACES'})

    @staticmethod
    def _converted_mesh_placement(instance):
        # Blender prefixes the instance path with the geometry component
        # index and pads the remainder with INT_MAX. A direct object has no
        # path. Only keep scalar values beyond the current iteration step.
        obj = instance.object
        source = obj.original
        owner = instance.parent.original if instance.is_instance else source
        path = ()
        if instance.is_instance:
            path = tuple(i for i in instance.persistent_id if i != 0x7fffffff)
        if obj.type == 'MESH':
            path = path[1:]
        return (source.as_pointer(), owner.as_pointer(), path,
                tuple(v for row in instance.matrix_world for v in row))

    def count_instance(self, deg_instance):
        key = self.instance_key(deg_instance)
        self.occurrences.setdefault(key, 0)
        if self.is_prototype(deg_instance):
            return

        # Text, metaball and surface conversions can appear twice in the
        # dependency graph. Prefer the nonempty mesh component of the same
        # placement when both records pass the export filters.
        obj = deg_instance.object
        if obj.type in self.MESH_COMPONENT_SOURCES:
            placement = self._converted_mesh_placement(deg_instance)
            if placement in self._mesh_components:
                return
            self._pending_conversions[placement] = key
        elif (obj.type == 'MESH' and deg_instance.is_instance
              and obj.original.type in self.MESH_COMPONENT_SOURCES
              and deg_instance.persistent_id[0] == 0 and len(obj.data.polygons)):
            placement = self._converted_mesh_placement(deg_instance)
            self._mesh_components.add(placement)
            fallback = self._pending_conversions.pop(placement, None)
            if fallback is not None:
                self.occurrences[fallback] -= 1
        self.occurrences[key] += 1

    def export_instance(self, deg_instance):
        if (deg_instance.object.type in self.MESH_COMPONENT_SOURCES
                and self._converted_mesh_placement(deg_instance) in self._mesh_components):
            return
        count = self.occurrences[self.instance_key(deg_instance)]
        if self.final_meshes is not None:
            self.final_meshes.check_instance(deg_instance, count)
        if count == 0:
            return
        ctx = self.export_ctx
        animation = ctx.motion.transform(ctx, deg_instance) if ctx.motion else None
        from .materials.materialx import wants_opaque_film
        if any(wants_opaque_film(mat) for mat in self.materials(deg_instance.object)):
            self._require_opaque_film_placement(deg_instance, count)
            self.export_single(deg_instance, opaque_film_geometry=True)
            return
        if hasattr(ctx, 'medium_integrator') and any(
                media.has_volume_boundary(m) for m in self.materials(deg_instance.object)):
            if self.is_prototype(deg_instance):
                return
            if ctx.use_volumes:
                media.check_visibility(
                    deg_instance.object,
                    visible_shadow=self._placement_shadow_visibility(deg_instance))
                if animation is not None:
                    raise ValueError('Moving medium boundaries are unsupported.')
            # Each occurrence owns a separate world-space boundary, including
            # its sensor containment test. Never cache it in a shapegroup.
            name = bpy.path.clean_name(deg_instance.object.name_full)
            self.export_plain(deg_instance, f'{name}-{ctx.counter}' if count > 1 else name)
        elif count == 1 and animation is None:
            # A single static shape can have its transform baked in.
            if not self.is_prototype(deg_instance):
                self.export_single(deg_instance)
        else:
            self.export_instanced(deg_instance, animation)

    def _require_opaque_film_placement(self, instance, count):
        from ...io.exporter.export_context import ExportLoss

        obj = instance.object
        ctx = self.export_ctx
        matrix = np.asarray(ctx.axis_mat @ instance.matrix_world)
        if (instance.is_instance or self.is_prototype(instance)
                or count != 1 or ctx.motion is not None or ctx.material_override is not None
                or obj.type != 'MESH' or not obj.is_evaluated
                or len(self.materials(obj)) != 1 or obj.modifiers
                or (self.final_meshes is not None and self.final_meshes.meshes)
                or not obj.visible_shadow
                or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[:3, :3], np.eye(3))
                or not np.array_equal(matrix[3], [0., 0., 0., 1.])):
            raise ExportLoss('materialx_opaque_film_geometry',
                             f'Opaque film on "{obj.name}" needs a static direct evaluated triangle '
                             'mesh with one material and translation-only placement.')
        mesh = obj.data
        if (mesh.has_custom_normals or not any(uv.active_render for uv in mesh.uv_layers)
                or any(poly.use_smooth or poly.loop_total != 3 for poly in mesh.polygons)):
            raise ExportLoss('materialx_opaque_film_geometry',
                             f'Opaque film on "{obj.name}" needs flat triangles with primary UVs and without custom normals.')

    def export_single(self, deg_instance, *, opaque_film_geometry=False):
        key = self.instance_key(deg_instance)
        if key in self.group_ids:
            return
        self.group_ids[key] = None
        name_clean = bpy.path.clean_name(deg_instance.object.name_full)
        self.export_plain(deg_instance, name_clean, opaque_film_geometry=opaque_film_geometry)

    def export_plain(self, deg_instance, name_clean, *, opaque_film_geometry=False):
        '''Export one occurrence as plain shapes carrying their own
        object-to-world transform.'''
        export_ctx = self.export_ctx
        to_world = export_ctx.transform_matrix(deg_instance.matrix_world)
        b_object = deg_instance.object
        visible_shadow = self._placement_shadow_visibility(deg_instance)
        exclude_shadow = not visible_shadow and self._uses_shape_shadow_visibility(b_object)
        converted, skin_part = self.convert_parts(b_object, name_clean, deg_instance.matrix_world,
                                                  visible_shadow=visible_shadow,
                                                  opaque_film_geometry=opaque_film_geometry)
        if skin_part is not None:
            from .materials import skin
            if (deg_instance.is_instance or export_ctx.motion is not None or
                    b_object.type != 'MESH' or not b_object.is_evaluated):
                skin.unsupported(f'Skin owner "{name_clean}" requires one direct static mesh placement.')
            skin.bind(export_ctx, *skin_part)
        if any(emitter is not None and visibility in {'all', 'primary'}
               for _, _, emitter, visibility, _, _ in converted):
            check_emitter_camera_visibility(export_ctx, deg_instance)
        final = (self.final_meshes is not None and self.final_meshes.used and
                 deg_instance.object.original.session_uid in self.final_meshes.used)
        if final and deg_instance.object.original.session_uid in self.final_meshes.local_shading:
            # Preserve interpolation in object space even for a single
            # occurrence. An emitter cannot be instanced by Mitsuba.
            group = {'type': 'shapegroup'}
            for name, bsdf_id, emitter, visibility, mi_mesh, disp in converted:
                if emitter is not None:
                    from .. import ConversionError
                    raise ConversionError(
                        f'Final mesh "{name_clean}" needs local shading and cannot be an emitter.')
                group[export_ctx.sanitize(name)] = self.make_entry(
                    name, bsdf_id, None, visibility, mi_mesh, disp, final_placement=to_world,
                    exclude_shadow=exclude_shadow)
            if len(group) > 1:
                group_id = f'mesh-{name_clean}'
                export_ctx.data_add(group, name=group_id)
                export_ctx.data_add({'type': 'instance', 'shape': export_ctx.create_ref(group_id),
                                     'to_world': to_world})
            return
        for name, bsdf_id, emitter, visibility, mi_mesh, disp in converted:
            entry = self.make_entry(name, bsdf_id, emitter, visibility,
                                    mi_mesh, disp, to_world,
                                    final_placement=to_world if final else None,
                                    exclude_shadow=exclude_shadow)
            if (emitter is not None and entry['type'] == 'packed' and skin_part is None
                    and emitter.get('sampling_weight', 1.) > 0.):
                export_ctx.mark_camera_hidden_emitter(entry, deg_instance)
            if skin_part is not None:
                entry['local_ray_queries'] = True
                if name == skin_part[0]:
                    entry['id'] = export_ctx.sanitize(f'mesh-{name}')
                if len(converted) > 1:
                    entry['local_ray_group'] = export_ctx.sanitize(f'mesh-{name_clean}')
            if export_ctx.export_ids or skin_part is not None:
                export_ctx.data_add(entry, name=f'mesh-{name}')
            else:
                export_ctx.data_add(entry)

    def uses_emitter(self, b_object):
        '''Whether any material of the object exports an emitter.'''
        for material in self.materials(b_object):
            if material is not None and \
                    material_refs(self.export_ctx, material)[1] is not None:
                return True
        return False

    def export_instanced(self, deg_instance, animation=None):
        from .materials.autobump import needs_placement
        export_ctx = self.export_ctx
        key = self.instance_key(deg_instance)
        if key not in self.group_ids:
            self.group_ids[key] = None
            b_object = deg_instance.object
            name_clean = bpy.path.clean_name(b_object.name_full)
            if self.uses_emitter(b_object):
                export_ctx.log(
                    f'Object "{b_object.name_full}" has an emissive '
                    'material, which Mitsuba does not '
                    'support on instanced shapes. Exporting each occurrence '
                    'as a separate shape.', 'WARN')
                self.group_ids[key] = self.EMITTER_FALLBACK
            elif any(needs_placement(export_ctx, material_refs(export_ctx, mat)[0])
                     for mat in self.materials(b_object) if mat is not None):
                # A single object-space displacement template would otherwise
                # give every placement the same projected slope.
                self.group_ids[key] = self.BUMP_FALLBACK
            else:
                visible_shadow = self._placement_shadow_visibility(deg_instance)
                exclude_shadow = not visible_shadow and self._uses_shape_shadow_visibility(b_object)
                converted, skin_part = self.convert_parts(b_object, name_clean, visible_shadow=visible_shadow)
                if skin_part is not None:
                    from .materials import skin
                    skin.unsupported(f'Skin owner "{name_clean}" cannot be placed by a shapegroup.')
                group = {'type': 'shapegroup'}
                for name, bsdf_id, emitter, visibility, mi_mesh, disp \
                        in converted:
                    group[export_ctx.sanitize(name)] = \
                        self.make_entry(name, bsdf_id, emitter, visibility,
                                        mi_mesh, disp, exclude_shadow=exclude_shadow)
                if len(group) > 1:
                    object_id = f'mesh-{name_clean}'
                    export_ctx.data_add(group, name=object_id)
                    self.group_ids[key] = object_id

        object_id = self.group_ids[key]
        if object_id is self.EMITTER_FALLBACK or object_id is self.BUMP_FALLBACK:
            if animation is not None:
                reason = ('emission' if object_id is self.EMITTER_FALLBACK
                          else 'object-space displacement bump')
                export_ctx.scene_loss('motion_blur_dropped',
                    f'Mesh "{deg_instance.object.name}" with {reason} cannot be '
                    'instanced. Using its mid-exposure pose.')
            if not self.is_prototype(deg_instance):
                count = self.fallback_counts.get(key, 0)
                self.fallback_counts[key] = count + 1
                name_clean = bpy.path.clean_name(
                    deg_instance.object.name_full)
                self.export_plain(deg_instance, f'{name_clean}-{count:03d}')
            return
        if object_id is not None and not self.is_prototype(deg_instance):
            export_ctx.data_add({
                'type': 'instance',
                'shape': export_ctx.create_ref(object_id),
                'to_world': animation if animation is not None else
                    export_ctx.transform_matrix(deg_instance.matrix_world)
            })

    def convert_parts(self, b_object, name_clean, matrix=None, *, opaque_film_geometry=False,
                      visible_shadow=None):
        '''Convert the object into one (name, bsdf_id, emitter, visibility,
        mesh) tuple per non-empty material slot. Parts that no ray type can
        see are left out.'''
        if b_object.type == 'MESH':
            b_mesh = b_object.data
        else: # Metaballs, text, surfaces
            b_mesh = b_object.to_mesh()

        if visible_shadow is None:
            visible_shadow = b_object.visible_shadow
        try:
            return self._convert_mesh(b_object, b_mesh, name_clean, matrix,
                                      visible_shadow=visible_shadow,
                                      opaque_film_geometry=opaque_film_geometry)
        finally:
            if b_object.type != 'MESH':
                b_object.to_mesh_clear()

    def _convert_mesh(self, b_object, b_mesh, name_clean, matrix=None, *, visible_shadow,
                      opaque_film_geometry=False):
        export_ctx = self.export_ctx
        slots = self.materials(b_object)
        final = (self.final_meshes.take(b_object, matrix, slots)
                 if self.final_meshes is not None else None)
        mesh_data = MeshData(export_ctx, b_mesh, name_clean, final, slots=slots)
        if mesh_data.prim_count == 0:
            return [], None

        if opaque_film_geometry:
            from ...io.exporter.export_context import ExportLoss
            translation = np.asarray((export_ctx.axis_mat @ matrix).translation, dtype=np.float32)
            # Packed vertices use float32. Reject faces that collapse in the
            # uploaded coordinates, including after a large translation.
            corners = mesh_data.loop_vert.reshape(-1, 3)
            if mesh_data.uvs is None or not np.isfinite(mesh_data.uvs).all():
                raise ExportLoss('materialx_opaque_film_geometry',
                                 f'Opaque film on "{name_clean}" needs finite primary UVs.')
            for start in range(0, len(corners), 65536):
                with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                    points = mesh_data.positions[corners[start:start + 65536]] + translation
                    area = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                    area2 = np.sum(np.square(area), axis=1)
                if not np.isfinite(area2).all() or not np.all(area2 > 0.):
                    raise ExportLoss('materialx_opaque_film_geometry',
                                     f'Opaque film on "{name_clean}" requires finite nondegenerate triangles.')

        # Mitsuba applies the visibility per shape, and an emissive part is
        # judged by different flags than a plain one
        visibility = {
            False: ray_visibility(b_object, False, visible_shadow=visible_shadow),
            True: ray_visibility(b_object, True, visible_shadow=visible_shadow),
        }
        wrap_shadowless = not visible_shadow and not self._uses_shape_shadow_visibility(b_object)

        # One entry per material slot: (name, bsdf_id, emitter_dict,
        # visibility, prim_mask), and the displacement of each part by name
        from .materials.displacement import (check_displacements,
                                             material_displacement)
        parts = []
        calibrated = {}
        emissions = getattr(export_ctx, 'measured_mesh_emissions', None)
        displacements = {}
        if len(slots) == 0:
            if visibility[False] is None:
                return [], None

            parts.append((name_clean,
                          default_bsdf_id(export_ctx),
                          None,
                          visibility[False],
                          None))
        else:
            used_names = {export_ctx.sanitize(f'{name_clean}-slot{i}')
                          for i, slot in enumerate(slots) if slot is None}
            for mat_nr, material in enumerate(slots):
                prim_mask = None
                if export_ctx.material_override is None:
                    prim_mask = mesh_data.prim_mats == mat_nr
                    if not prim_mask.any():
                        continue
                if material is None:
                    # Blender renders faces assigned to an empty slot with
                    # its default material
                    if visibility[False] is None:
                        continue

                    parts.append((f'{name_clean}-slot{mat_nr}',
                                  default_bsdf_id(export_ctx),
                                  None,
                                  visibility[False],
                                  prim_mask))
                    continue
                # Distinct names can coincide after filename and parser
                # sanitization. Displacement is also indexed by this key.
                base = bpy.path.clean_name(f'{name_clean}-{material.name}')
                name, suffix = base, 0
                while export_ctx.sanitize(name) in used_names:
                    suffix += 1
                    name = f'{base}-{suffix:03d}'
                used_names.add(export_ctx.sanitize(name))
                if hasattr(export_ctx, 'medium_integrator') and not opaque_film_geometry:
                    media.material(export_ctx, material)
                bsdf_id, emitter = material_refs(
                    export_ctx, material, opaque_film_geometry=opaque_film_geometry,
                    has_uvs=mesh_data.uvs is not None)
                part_visibility = visibility[emitter is not None]
                from .materials.shadowless import is_shadowless
                camera_only = not visible_shadow and part_visibility == 'primary'
                if camera_only or wrap_shadowless or is_shadowless(export_ctx, bsdf_id):
                    # Keep the camera class through smooth glass on camera-only
                    # parts and on the older shadowless approximation.
                    from .materials.primary import (primary_material,
                                                    refractive)
                    if refractive(export_ctx, bsdf_id):
                        bsdf_id = primary_material(export_ctx, bsdf_id)
                        part_visibility = \
                            'primary' if b_object.visible_camera else None
                if part_visibility is None:
                    continue

                if emissions is not None and emissions.measures(material):
                    calibrated[len(parts)] = material
                parts.append((name, bsdf_id, emitter, part_visibility,
                              prim_mask))
                # Each slot is displaced on its own, like the parts are
                # exported; a seam between slots with different
                # displacements may open up
                if final is None:
                    displacements[name] = material_displacement(export_ctx, material)

        if wrap_shadowless:
            # Keep the fallback on renderers or shapes without native masking.
            from .materials.shadowless import shadowless_material
            parts = [(name, bsdf_id if part_visibility == 'primary'
                      else shadowless_material(export_ctx, bsdf_id),
                      emitter, part_visibility, prim_mask)
                     for name, bsdf_id, emitter, part_visibility, prim_mask
                     in parts]

        # The material suffix only serves to tell several parts apart. An
        # object that stays in one piece keeps its own name, and the bsdf
        # reference of the shape already records the material.
        if len(parts) == 1:
            displacements[name_clean] = displacements.get(parts[0][0])
            parts[0] = (name_clean, *parts[0][1:])
        if final is None:
            check_displacements(export_ctx, b_object, b_mesh, name_clean,
                                mesh_data.uvs is not None, displacements)

        skin_parts = [(name, export_ctx.skin_materials[bsdf_id])
                      for name, bsdf_id, _, _, _ in parts
                      if bsdf_id in export_ctx.skin_materials]
        if skin_parts:
            from .materials import skin
            if (len(skin_parts) != 1 or matrix is None or final is not None or
                    not visible_shadow or any(d is not None for d in displacements.values()) or
                    any(emitter is not None or visibility != 'all'
                        for _, _, emitter, visibility, _ in parts)):
                skin.unsupported(f'Skin owner "{name_clean}" requires a complete opaque '
                                  'closed mesh with one Skin material slot.')
            for part, bsdf_id, _, _, _ in parts:
                if (bsdf_id not in export_ctx.skin_materials
                        and not skin.opaque_boundary(export_ctx, export_ctx.data_get(bsdf_id))):
                    skin.unsupported(f'Skin owner "{name_clean}" needs an opaque adjacent '
                                     f'material slot at "{part}".')
            skin.check_geometry(export_ctx, mesh_data, matrix, name_clean)

        from .materials.layered_emission import bind_emission_normals
        parts = bind_emission_normals(export_ctx, mesh_data, parts, matrix, displacements)
        if getattr(export_ctx, 'volume_materials', None):
            media.check_boundary(export_ctx, b_mesh, parts, matrix, displacements)
        from .materials.coordinates import attach_coordinates
        parts = attach_coordinates(export_ctx, b_mesh, mesh_data, parts,
                                   displaced=any(d is not None for d in displacements.values()),
                                   vertex_groups=b_object.vertex_groups)
        # Mesh-specific fields can copy the cached emitter dictionary.
        # Assign the measured slot token only after those copies.
        for i, material in calibrated.items():
            name, bsdf_id, emitter, part_visibility, prim_mask = parts[i]
            if emitter and '_texspace' in emitter:
                from .materials.coordinates import emitter_coordinates
                emitter = emitter_coordinates(emitter, export_ctx.transform_matrix(matrix), mesh_data)
            emitter = emissions.placement(
                material, emitter, b_object, matrix, export_ctx.bindings.obj['Moving'],
                images=getattr(export_ctx, 'exported_images', None), uvs=mesh_data.uvs)
            _check_emitting_area(mesh_data, prim_mask, export_ctx.axis_mat @ matrix, name)
            parts[i] = name, bsdf_id, emitter, part_visibility, prim_mask
        mesh_props = None
        if opaque_film_geometry:
            import mitsuba as mi
            mesh_props = mi.Properties()
            mesh_props['face_normals'] = True
        converted = [(name, bsdf_id, emitter, part_visibility,
                      make_mesh(mesh_data, name, prim_mask, mesh_props),
                      displacements.get(name))
                     for name, bsdf_id, emitter, part_visibility, prim_mask
                     in parts]

        skin_part = None
        if skin_parts:
            name, fields = skin_parts[0]
            if b_object.original.name_full in getattr(export_ctx, 'skin_shadow_geometry_owners', ()):
                fields = dict(fields, **skin.shadow_geometry(export_ctx, b_object, b_mesh, matrix))
            bsdf_id, = [bsdf for part_name, bsdf, *_ in converted if part_name == name]
            skin_part = name, fields, bsdf_id
        return converted, skin_part

    def make_entry(self, name, bsdf_id, emitter, visibility, mi_mesh,
                   displacement, to_world=None, *, final_placement=None,
                   exclude_shadow=False):
        '''Return the scene dict entry of a converted mesh part.'''
        export_ctx = self.export_ctx
        # Every mesh goes into one shared .packed container, addressed by
        # the index it was appended at
        entry = {
            'type': 'packed',
            'filename': export_ctx.packed_filename(),
            'index': export_ctx.add_packed_mesh(mi_mesh),
        }
        if displacement is not None:
            from .materials.displacement import displaced_entry
            entry = displaced_entry(export_ctx, entry, displacement, to_world,
                                    name)
        from .materials.autobump import specialize_bump
        final = final_placement is not None
        placement = final_placement if final else to_world
        surface_id = specialize_bump(export_ctx, bsdf_id, placement, name, final=final)
        entry['bsdf'] = export_ctx.create_ref(surface_id)
        if to_world is not None:
            entry['to_world'] = to_world
        if getattr(export_ctx, 'volume_materials', None):
            media.bind_boundary(export_ctx, entry, bsdf_id, mi_mesh)
        if emitter is not None:
            from .materials.coordinates import emitter_coordinates
            entry['emitter'] = emitter_coordinates(emitter, to_world)
        from .materials.visibility import apply_visibility
        apply_visibility(export_ctx, entry, bsdf_id,
                         exclude_shadow=exclude_shadow and visibility != 'primary')
        if visibility != 'all':
            entry['visibility'] = visibility
        if (emitter is not None and emitter.get('sampling_weight', 1.) != 0.
                and visibility in ('all', 'secondary') and export_ctx.authored_flat_lights()):
            from .flat_light_distribution import triangle_area
            area = triangle_area(mi_mesh, to_world) if entry['type'] == 'packed' else None
            export_ctx.flat_emissive_meshes.append((entry, area))
        return entry
