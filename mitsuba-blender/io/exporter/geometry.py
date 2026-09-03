import os
import bpy

from .materials import (export_material, material_id, material_needs_object_space,
                        material_needs_generated)
from .export_context import Files


def active_uv_layer_names(b_mesh):
    """The UV layer that gets exported: the one active for render (always the only one when
    there is only one). Returned as a set so the caller's difference is well defined even on
    a mesh with no UVs at all."""
    names = {uv.name for uv in b_mesh.uv_layers if uv.active_render}
    if not names and len(b_mesh.uv_layers) == 1:
        names = {b_mesh.uv_layers[0].name}
    # A node naming no layer means "the active one", spelled as the empty string.
    names.add('')
    return names


def _tree_uv_names(node_tree, out, depth=0):
    if node_tree is None or depth > 8:
        return
    for node in node_tree.nodes:
        if node.type == 'UVMAP':
            out.add(getattr(node, 'uv_map', '') or '')
        elif node.type == 'ATTRIBUTE' and getattr(node, 'attribute_type', 'GEOMETRY') == 'GEOMETRY':
            out.add(getattr(node, 'attribute_name', '') or '')
        elif node.type == 'NORMAL_MAP':
            out.add(getattr(node, 'uv_map', '') or '')
        elif node.type == 'TANGENT' and getattr(node, 'direction_type', '') == 'UV_MAP':
            out.add(getattr(node, 'uv_map', '') or '')
        elif node.type == 'GROUP':
            _tree_uv_names(node.node_tree, out, depth + 1)


def referenced_uv_layers(b_mesh):
    """Every UV layer NAMED by a node in any material on this mesh."""
    names = set()
    for mat in b_mesh.materials:
        if mat is not None and getattr(mat, 'node_tree', None) is not None:
            _tree_uv_names(mat.node_tree, names)
    # An Attribute node can name a colour or a custom attribute rather than a UV layer, so
    # only names that ARE UV layers on this mesh count.
    layer_names = {uv.name for uv in b_mesh.uv_layers}
    return {n for n in names if n in layer_names or n == ''}


def _sharp_edge_count(b_mesh):
    """How many edges of `b_mesh` are marked sharp. Zero when the attribute is absent."""
    attr = b_mesh.attributes.get('sharp_edge') if hasattr(b_mesh, 'attributes') else None
    if attr is None:
        return 0
    return sum(1 for d in attr.data if d.value)


def _has_split_normals(b_mesh):
    """Whether this mesh is shaded with corner normals that differ from its vertex normals.

    Two independent causes, and `sharp_face` is NEITHER of them -- that one the exporter
    already carries as its own property:
      * an edge marked sharp, which splits the corners around it;
      * a custom split-normal layer authored on the mesh.
    """
    if getattr(b_mesh, 'has_custom_normals', False):
        return True
    return _sharp_edge_count(b_mesh) > 0


def slot_material(b_object, b_mesh, mat_nr):
    """The material Blender would actually shade slot `mat_nr` of `b_object` with.

    A material slot takes its material from the MESH or from the OBJECT
    (`b_object.material_slots[i].link`), and the object link is the standard way to give two
    users of one mesh different materials -- Cycles honours it via `BKE_object_material_get`.
    This exporter read `b_mesh.materials[mat_nr]` everywhere, which is the DATA side only, so
    an object-linked slot exported the mesh's material (usually `None`, i.e. no material at
    all) on every such object.

    `material_slots[i].material` is the resolved answer for either link, so it is what is read
    here. The mesh is still the fallback for the objects that have no slots to ask -- a
    temporary mesh from `to_mesh()` on a type whose slot list does not line up.
    """
    slots = getattr(b_object, 'material_slots', None)
    if slots is not None and 0 <= mat_nr < len(slots):
        return slots[mat_nr].material
    if 0 <= mat_nr < len(b_mesh.materials):
        return b_mesh.materials[mat_nr]
    return None


def generated_attribute(b_mesh):
    """Blender's Generated texture coordinate, one float3 per vertex.

    This is Cycles' `attr_create_generated` (intern/cycles/blender/mesh.cpp) with its
    `mesh_texture_space` (intern/cycles/blender/util.h), including the degenerate axis:
    where `texspace_size` is zero Cycles leaves the scale at 0 and the offset at -0.5, so
    that component comes out 0.5 rather than 0.

    Cycles has a second branch, reading the CD_ORCO layer to get the UNDEFORMED positions.
    It is not taken here, and that is MEASURED rather than assumed: a plane with an ARRAY
    modifier, shaded by its own Generated coordinate and rendered by Cycles, ramps 0 -> 2
    across the union of the two copies -- the evaluated positions against the ORIGINAL
    mesh's texture space, which is exactly this arithmetic. (Blender's Python API agrees
    from the other side: `MeshVertex.undeformed_co` equals `co` on every object in the 4.1
    splash scene, with and without `preserve_all_data_layers`.)

    Baking it per vertex rather than mapping `si.p` in the plugin is what makes it work
    under instancing and particle systems, where one mesh is placed by many transforms and
    there is no single object frame to map through.
    """
    import numpy as np
    n = len(b_mesh.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    b_mesh.vertices.foreach_get('co', co)
    loc = np.array(b_mesh.texspace_location[:], dtype=np.float32)
    size = np.array(b_mesh.texspace_size[:], dtype=np.float32)
    nz = size != 0.0
    scale = np.where(nz, 0.5 / np.where(nz, size, 1.0), 0.0).astype(np.float32)
    offset = (loc * scale - np.float32(0.5)).astype(np.float32)
    return np.ascontiguousarray(co.reshape(n, 3) * scale - offset, dtype=np.float32)


def _srgb_to_linear(c):
    """dr::srgb_to_linear, vectorized over a numpy array: what the retired `blender`
    shape plugin applied to byte-backed corner colors, which are sRGB-encoded."""
    import numpy as np
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92,
                    ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def convert_mesh(export_ctx, b_mesh, matrix_world, name, mat_nr, generated=None):
    '''
    Build a mitsuba Mesh from (the part of) a blender mesh (assigned to material
    slot `mat_nr`) and return it.

    This used to hand raw Blender pointers to the fork's `blender` shape plugin via
    `load_dict`. That plugin does not exist on the master-port mitsuba: upstream
    superseded it with `Mesh.from_corners`, which takes the same corner-indexed
    layout Blender natively has -- positions per vertex, normals/UVs/colors per
    face corner -- and welds/splits vertices itself. So the arrays are extracted
    here with `foreach_get` and fed to `from_corners` directly:

      * records are Blender's LOOPS (one entry per corner of every polygon), and
        `corner_index` is the loop-triangle table, so the per-loop pools are
        passed without a per-triangle gather;
      * the transform rides in as the mesh's `to_world` (a `Properties` entry),
        which `from_corners` bakes into positions and normals -- including the
        winding reversal under a negative determinant, which the old plugin
        never did;
      * a globally flat-shaded mesh becomes `face_normals=True` with no normal
        array at all, exactly as before;
      * exactly-zero corner normals (degenerate source geometry) are passed
        through: upstream's mesh reverts them to the geometric normal at
        shading time, which is what the old plugin's load-time fallback
        approximated.

    Params
    ------
    export_ctx:   The export context.
    b_mesh:       The blender mesh to export.
    matrix_world: The mesh's transform matrix.
    name:         The name to give to the mesh. It will not be saved, so this is mostly
                  for logging/debug purposes.
    mat_nr:       The material ID to export.
    generated:    Optional per-vertex float3 array carrying Blender's Generated
                  texture coordinate, exported as the `vertex_generated` mesh
                  attribute.
    '''
    import numpy as np
    from mitsuba import Mesh, Properties

    # Compute the triangle tesselation
    b_mesh.calc_loop_triangles()

    tri_count = len(b_mesh.loop_triangles)
    if tri_count == 0:
        export_ctx.log(f"Mesh: {name} has no faces. Skipping.", 'WARN', key='faceless_mesh')
        return

    # HSR: this used to fire on the COUNT of UV layers, which reports a loss for a layer
    # nothing reads. Blender's own 4.1 splash scene has seven such meshes -- a second layer
    # left over from modelling, referenced by no node in any of the mesh's materials -- and
    # under the loss guard that stopped the export of a scene that would have rendered
    # identically. What is actually lost is a layer some node NAMES, so that is what is
    # tested.
    extra = referenced_uv_layers(b_mesh) - active_uv_layer_names(b_mesh)
    if extra:
        export_ctx.log(
            f"Mesh: '{name}' has material(s) reading UV layer(s) {sorted(extra)}, which are "
            f"not the one set active for render. Mitsuba carries a single UV set, so those "
            f"lookups would use the wrong coordinates.", 'WARN', key='extra_uv_layers')

    vert_count = len(b_mesh.vertices)
    loop_count = len(b_mesh.loops)

    # The triangle tesselation: 3 loop (corner) indices per triangle, and the
    # polygon each triangle came from (for the per-face material and smooth flags).
    tri_loops = np.empty(tri_count * 3, dtype=np.int32)
    b_mesh.loop_triangles.foreach_get('loops', tri_loops)
    tri_polys = np.empty(tri_count, dtype=np.int32)
    b_mesh.loop_triangles.foreach_get('polygon_index', tri_polys)

    # Only the faces of material slot `mat_nr` are exported -- mitsuba supports a
    # single BSDF per shape, so the mesh is split into one part per slot.
    poly_count = len(b_mesh.polygons)
    if len(b_mesh.materials) > 0 and poly_count > 0:
        mat_indices = np.empty(poly_count, dtype=np.int32)
        b_mesh.polygons.foreach_get('material_index', mat_indices)
        keep = mat_indices[tri_polys] == mat_nr
        if not keep.all():
            tri_loops = np.ascontiguousarray(
                tri_loops.reshape(-1, 3)[keep].reshape(-1))
            tri_polys = tri_polys[keep]
    if tri_loops.size == 0:
        # No face carries this material: nothing to export for this part.
        return None

    positions = np.empty(vert_count * 3, dtype=np.float32)
    b_mesh.vertices.foreach_get('co', positions)
    positions = positions.reshape(vert_count, 3)

    corner_vertex = np.empty(loop_count, dtype=np.int32)
    b_mesh.loops.foreach_get('vertex_index', corner_vertex)

    # Determine whether the mesh is globally flat shaded. Like the retired plugin,
    # this is decided over the WHOLE mesh, not the material subset: a globally flat
    # mesh carries no normals at all (`face_normals=True`), a mixed one carries
    # corner normals, which equal the face normal on its flat faces.
    smooth = np.zeros(poly_count, dtype=bool)
    if poly_count > 0:
        b_mesh.polygons.foreach_get('use_smooth', smooth)
    mesh_flat = not bool(smooth.any())

    corner_normals = None
    if not mesh_flat:
        # CORNER (split) normals -- the normals Blender and Cycles actually SHADE with.
        # One per LOOP; they differ from the per-vertex average wherever an edge is
        # marked sharp, a custom split-normal layer exists, or a Smooth-by-Angle
        # modifier has split a crease -- and they equal the face normal on flat faces,
        # so one array carries the mixed flat/smooth case too. `corner_normals` exists
        # from Blender 4.1; it is verified to have per-loop length rather than assumed.
        b_corner_normals = getattr(b_mesh, 'corner_normals', None)
        if b_corner_normals is not None and len(b_corner_normals) == loop_count:
            corner_normals = np.empty(loop_count * 3, dtype=np.float32)
            b_corner_normals.foreach_get('vector', corner_normals)
            corner_normals = corner_normals.reshape(loop_count, 3)
        else:
            # Pre-4.1 fallback: expand the per-vertex normals per loop, and give the
            # loops of flat-shaded faces their polygon's normal (what the retired
            # plugin's flat branch stored). Custom split normals cannot be carried
            # this way, so that loss is reported rather than silent.
            if _has_split_normals(b_mesh):
                export_ctx.log(
                    "Mesh '%s': %d edge(s) are marked sharp (or the mesh carries custom "
                    "split normals) and this Blender build exposes no `corner_normals` "
                    "array to export them. Cycles shades the crease split; Mitsuba will "
                    "shade it smooth, which shows up as a specular band along the crease "
                    "on glossy materials."
                    % (name, _sharp_edge_count(b_mesh)), 'WARN',
                    key='split_normals_dropped')
            vertex_normals = np.empty(vert_count * 3, dtype=np.float32)
            b_mesh.vertex_normals.foreach_get('vector', vertex_normals)
            corner_normals = np.ascontiguousarray(
                vertex_normals.reshape(vert_count, 3)[corner_vertex])
            if not smooth.all():
                poly_normals = np.empty(poly_count * 3, dtype=np.float32)
                b_mesh.polygons.foreach_get('normal', poly_normals)
                loop_totals = np.empty(poly_count, dtype=np.int32)
                b_mesh.polygons.foreach_get('loop_total', loop_totals)
                loop_poly = np.repeat(np.arange(poly_count), loop_totals)
                flat_loops = ~smooth[loop_poly]
                corner_normals[flat_loops] = \
                    poly_normals.reshape(poly_count, 3)[loop_poly[flat_loops]]

    # The UV layer that gets exported: the one active for render. Blender's V axis
    # points up, mitsuba's texture space starts at the top, hence the flip.
    uvs = None
    for uv_layer in b_mesh.uv_layers:
        if uv_layer.active_render: # If there is only 1 UV layer, it is always active
            uvs = np.empty(loop_count * 2, dtype=np.float32)
            if uv_layer.name in b_mesh.attributes:
                b_mesh.attributes[uv_layer.name].data.foreach_get('vector', uvs)
            else:
                uv_layer.data.foreach_get('uv', uvs)
            uvs = uvs.reshape(loop_count, 2)
            uvs[:, 1] = 1.0 - uvs[:, 1]
            break

    attrs = {}
    for color_layer in getattr(b_mesh, 'vertex_colors', []):
        col = np.empty(loop_count * 4, dtype=np.float32)
        if color_layer.name in b_mesh.attributes:
            # Attribute route: `color` is scene-linear by contract, so it is what
            # the mesh stores (the retired plugin linearized the raw sRGB bytes to
            # the same end).
            b_mesh.attributes[color_layer.name].data.foreach_get('color', col)
            col = col.reshape(loop_count, 4)[:, :3]
        else:
            # Legacy MeshLoopColor route: raw sRGB-encoded values.
            color_layer.data.foreach_get('color', col)
            col = _srgb_to_linear(col.reshape(loop_count, 4)[:, :3])
        attrs[f'vertex_{color_layer.name}'] = np.ascontiguousarray(col)

    if generated is not None:
        # Blender's Generated texture coordinate: a per-VERTEX float3, expanded to
        # the per-loop record layout `from_corners` takes. All corners of a vertex
        # agree on it, so the weld fuses them back and the mesh stores one value
        # per vertex, as the `vertex_generated` attribute. Deliberately NOT
        # transformed by `to_world`: it is an object-space quantity by construction.
        attrs['vertex_generated'] = np.ascontiguousarray(
            np.asarray(generated, dtype=np.float32)[corner_vertex])

    props = Properties()
    props.set_id(name)
    props['face_normals'] = mesh_flat
    # Apply coordinate change. `from_corners` bakes it into positions and normals,
    # reversing the triangle winding when the determinant is negative.
    if matrix_world:
        props['to_world'] = export_ctx.transform_matrix(matrix_world)

    mts_mesh = Mesh(props)
    mts_mesh.from_corners(positions=positions,
                          corner_vertex=corner_vertex,
                          corner_index=tri_loops,
                          normals=corner_normals,
                          texcoords=uvs,
                          attrs=attrs)
    return mts_mesh


# HSR: Blender's per-object RAY VISIBILITY (Object > Visibility > Ray Visibility). Cycles
# implements these six switches as per-object `PATH_RAY_*` bits tested during BVH traversal --
# an object with a bit cleared is simply not there for rays of that type -- and they are
# load-bearing in real scenes: the 4.1 splash scene alone clears `visible_shadow` on its
# window panes and `visible_camera` on 23 lamp meshes.
#
# They were DROPPED here, silently, which is the failure mode this exporter is not allowed to
# have: the render came out wrong and nothing said so. Mitsuba's `Shape` now carries the same
# six properties under Blender's own names, so five of them pass straight through; the sixth
# is refused below rather than dropped.
RAY_VISIBILITY_FLAGS = ('visible_camera', 'visible_diffuse', 'visible_glossy',
                        'visible_transmission', 'visible_volume_scatter', 'visible_shadow')


def ray_visibility(b_object):
    """The ray-visibility switches `b_object` has turned OFF, as Mitsuba shape properties.

    Only the non-default ones are emitted, so a scene that leaves them alone produces exactly
    the dict it produced before this existed.
    """
    params = {}
    for flag in RAY_VISIBILITY_FLAGS:
        if getattr(b_object, flag, True) is not False:
            continue
        if flag == 'visible_volume_scatter':
            # Dropped, and dropping it is exact rather than a fallback. The switch hides the
            # object from VOLUME SCATTER rays; those exist only where a volume does, and a
            # linked Volume socket is refused where it is written (`materials.py`). So in
            # every scene that reaches here Cycles casts no such ray either, and the flag
            # changes nothing in EITHER renderer.
            #
            # This used to raise, on the reasoning that exporting a property nothing tests
            # reads like support. The distinction that matters is not "does something read
            # it" but "can ignoring it change the image against Cycles" -- and here it
            # provably cannot. Refusing on it rejects scenes that export exactly, which is
            # the same over-strictness that rejected Blender's 4.1 splash scene over an
            # inert `volume_bounces = 12`.
            continue
        params[flag] = False
    return params


def export_object(deg_instance, export_ctx, is_particle):
    """
    Convert a blender object to mitsuba and save it as Binary PLY
    """

    b_object = deg_instance.object
    # Remove spurious characters such as slashes
    name_clean = bpy.path.clean_name(b_object.name_full)
    object_id = f"mesh-{name_clean}"

    is_instance_emitter = b_object.parent is not None and b_object.parent.is_instancer
    is_instance = deg_instance.is_instance

    # HSR: `shapegroup` REFUSES a child carrying an emitter -- "Instancing of emitters is
    # not supported" -- and Blender's own 4.1 splash scene instances an emissive lamp mesh.
    # Those objects get real geometry per placement instead: the PLY is still written once,
    # but each placement is its own `ply` shape with its own `to_world`, which is the only
    # arrangement Mitsuba renders. The parts are remembered here so the second and later
    # placements do not re-convert the mesh.
    emissive_instances = export_ctx.__dict__.setdefault('emissive_instances', {})

    # Use a ShapeGroup for instances and split meshes
    # TODO: Check if shapegroups for split meshes is worth it
    use_shapegroup = is_instance or is_instance_emitter or is_particle

    # HSR: the "already exported" test used to be `data_get(object_id) is None`, and that key
    # is written ONLY by the shapegroup branch below -- the plain branch registers `mesh-<part>`
    # or, when `export_ids` is False, an anonymous `elm__N`. The guard was therefore blind in
    # exactly one direction, and Blender's own 4.1 splash scene walks it: 20 objects arrive from
    # `depsgraph.object_instances` PLAIN FIRST and INSTANCED AFTER (`mesh-legs` is P I I I I).
    # The plain pass baked `matrix_world` into meshes/<part>.ply and added a top-level shape
    # with no `to_world`; the instanced pass then FAILED the guard, re-converted the same mesh
    # with `transform = None`, and REWROTE THAT SAME .ply WITH LOCAL-SPACE VERTICES. The
    # top-level shape was left pointing at it. 26 of 170 exported shapes were in that state.
    #
    # Not cosmetic. `legs` holds local coordinates spanning 710.841 m under a ~0.001
    # `matrix_world` that shrinks them to 0.711 m, so its orphaned top-level copy became a 710 m
    # object at the origin: outside the camera frustum, hence invisible in the image, but
    # squarely across the shadow rays from the building interior to the sun. A sun of ~2.3e-6 sr
    # is reachable essentially only by next-event estimation, so blocking those rays deletes it.
    # MEASURED as a controlled A/B over this one change: six lighting arms of Blender's 4.1 splash
    # scene, each rendered with the fix in and again with it out. Cycles never reads the export,
    # and its own means agree to ~1e-5 across the pair, which is what makes the deltas
    # attributable to this and nothing else. Mitsuba/Cycles, before -> after:
    #
    #     world, sun only     0.5772 -> 1.0215        all             0.8612 -> 0.9782
    #     world, full map     0.7380 -> 0.9694        emissive only   1.3339 -> 1.2772
    #     world, sky only     0.9415 -> 0.9991        lamps only      1.0173 -> 1.0144
    #
    # The sun arm is the diagnostic one. Clamping the world IMAGE DATABLOCK symmetrically in both
    # engines splits the map into sky and sun, and it was the SUN that was missing -- the sky,
    # which arrives from every direction and survives a single blocker, was already near parity.
    # The same envmap over an UNOCCLUDED grey sphere renders at 0.9999 (full map) and 1.0014 (sun
    # only), which is what exonerates the emitter, its warp, its orientation and NEE itself, and
    # points at occlusion instead. That control is unchanged by this fix, as it must be: it
    # deletes the scene and builds one sphere, so there is nothing left to be duplicated.
    #
    # Two defects are fixed here, and the second is why a suffix was not enough:
    #
    #  * The build cache is keyed by (object, SPACE) instead of by a key only one branch writes.
    #    That makes the guard two-sided AND order-independent -- I-then-P used to drop the plain
    #    placement outright, since it passed the guard and then matched neither emission branch.
    #  * Local-space parts are written under their own subdirectory, so one mesh's two spaces can
    #    never share a path again. The filename is now a function of everything that decides the
    #    bytes in it, which is the invariant that was actually violated. A name SUFFIX would not
    #    do: `<object>-<material>` is already the stem, so any suffix is reachable by a material
    #    named after it. A directory is not.
    geometry_cache = export_ctx.__dict__.setdefault('geometry_cache', {})
    cache_key = (object_id, use_shapegroup)

    # Only write to file objects that have never been exported before, IN THIS SPACE
    if cache_key not in geometry_cache and object_id not in emissive_instances:
        geometry_cache[cache_key] = True
        if b_object.type == 'MESH':
            b_mesh = b_object.data
        else: # Metaballs, text, surfaces
            b_mesh = b_object.to_mesh()

        # Convert the mesh into one mitsuba mesh per different material
        mat_count = len(b_mesh.materials)
        # Resolved ONCE, and every use below reads this rather than `b_mesh.materials`, so
        # the DATA-vs-OBJECT slot link is decided in exactly one place.
        slot_materials = [slot_material(b_object, b_mesh, i) for i in range(mat_count)]

        # Whether this mesh carries the Generated coordinate is decided BEFORE anything is
        # converted, because the mesh is built before its materials are, and a material
        # reading an attribute the mesh does not have fails inside the renderer rather than
        # here. Computed once for the object, shared by every material slot.
        generated = None
        if any(material_needs_generated(m) for m in slot_materials if m):
            generated = generated_attribute(b_mesh)
        converted_parts = []
        if is_instance or is_instance_emitter:
            transform = None
        else:
            transform = b_object.matrix_world


        # The object frame every object-space Texture Coordinate in this object's materials
        # will resolve against. Set before any material is converted, cleared after, so a
        # converter reaching for it outside an object cannot silently get a stale one.
        export_ctx.set_object_space(b_object, b_mesh,
                                    shared=(is_instance or is_particle or is_instance_emitter))

        if mat_count == 0: # No assigned material
            mts_mesh = convert_mesh(export_ctx, b_mesh, transform, name_clean, 0, generated)
            if mts_mesh is not None and mts_mesh.face_count() > 0:
                converted_parts.append((name_clean, -1, mts_mesh, None))
        else:
            refs_per_mat = {}
            for mat_nr in range(mat_count):
                mat = slot_materials[mat_nr]

                # HSR: AN EMPTY MATERIAL SLOT USED TO `continue`, WHICH DELETED ITS FACES.
                # Cycles does not: a null material resolves to the scene's `default_shader`
                # (`intern/cycles/blender/geometry.cpp`) and those faces are rendered. So the
                # slot is exported with the exporter's own `default-bsdf`, the same stand-in
                # the no-materials-at-all branch above already uses, instead of the geometry
                # being dropped in silence.
                #
                # It is a stand-in rather than a match -- `default-bsdf` is a two-sided
                # Mitsuba `diffuse` at ITS default reflectance, which is not Cycles' default
                # surface albedo -- so the substitution is reported below once it is known
                # that the slot actually carries faces. An empty slot with no faces on it is
                # not a loss and must not be reported as one.
                if mat is not None:
                    # Ensures that the exported mesh parts have unique names,
                    # even if multiple material slots refer to the same material.
                    n_mat_refs = refs_per_mat.get(mat.name, 0)
                    name = f'{name_clean}-{mat.name}'
                    if n_mat_refs >= 1:
                        name += f'-{n_mat_refs:03d}'
                else:
                    n_mat_refs = 0
                    # Named by SLOT INDEX, because there is no material name to use. The stem
                    # is only as unique as the object's own material names -- a material
                    # literally called `slot000-default` on the same object would collide --
                    # which is the same bound the `-{n_mat_refs:03d}` suffix above already
                    # lives under, and `data_add` would overwrite rather than merge.
                    name = f'{name_clean}-slot{mat_nr:03d}-default'

                mts_mesh = convert_mesh(export_ctx,
                                        b_mesh,
                                        transform,
                                        name,
                                        mat_nr,
                                        generated)
                if mts_mesh is not None and mts_mesh.face_count() > 0:
                    converted_parts.append((name, mat_nr, mts_mesh, mat))
                    if mat is not None:
                        refs_per_mat[mat.name] = n_mat_refs + 1

                        if n_mat_refs == 0:
                            # Only export this material once
                            export_material(export_ctx, mat, b_object)
                    else:
                        export_ctx.log(
                            f"Object '{b_object.name_full}': material slot {mat_nr} is empty "
                            f"and carries {mts_mesh.face_count()} face(s). Cycles shades "
                            f"those with its default surface; they are exported with this "
                            f"exporter's `default-bsdf`, whose albedo is not the same.",
                            'WARN', key='empty_material_slot')

        export_ctx.clear_object_space()

        if b_object.type != 'MESH':
            b_object.to_mesh_clear()

        group = {'type': 'shapegroup'}
        built_parts = []

        for (name, mat_nr, mts_mesh, part_mat) in converted_parts:
            name = name_clean if len(converted_parts) == 1 else name
            mesh_id = f"mesh-{name}"

            # Save as binary ply. `transform` decides the SPACE of the vertices in the
            # file -- world-baked for a plain placement, local when an `instance` will supply
            # the transform -- so it has to decide the path too; see the note above.
            rel_folder = export_ctx.subfolders['shape']
            if transform is None:
                rel_folder = f"{rel_folder}/local"
            mesh_folder = os.path.join(export_ctx.directory, *rel_folder.split('/'))
            if not os.path.isdir(mesh_folder):
                os.makedirs(mesh_folder)
            filepath = os.path.join(mesh_folder,  f"{name}.ply")
            mts_mesh.write_ply(filepath)

            # Build dictionary entry
            params = {
                'type': 'ply',
                'filename': f"{rel_folder}/{name}.ply"
            }

            # Add flat shading flag if needed
            if not mts_mesh.has_normals():
                params["face_normals"] = True

            # Add material info
            if part_mat is None:
                if not export_ctx.data_get('default-bsdf'): # We only need to add it once
                    default_bsdf = {
                        'type': 'twosided',
                        'id': 'default-bsdf',
                        'bsdf': {'type':'diffuse'}
                    }
                    export_ctx.data_add(default_bsdf)
                params['bsdf'] = export_ctx.create_ref('default-bsdf')
            else:
                mat_id = material_id(part_mat, b_object)
                if export_ctx.exported_mats.has_mat(mat_id): # Add one emitter *and* one bsdf
                    mixed_mat = export_ctx.exported_mats.mats[mat_id]
                    params['bsdf'] = export_ctx.create_ref(mixed_mat['bsdf'])
                    params['emitter'] = mixed_mat['emitter']
                else:
                    params['bsdf'] = export_ctx.create_ref(mat_id)

            # Ray visibility, from the two places it can come from.
            #
            # The OBJECT's own switches (Blender's Object > Visibility panel) ride on the
            # shape when the object is not instanced, and on the `instance` otherwise (see
            # below) -- that node is what stands for the individual Blender object.
            #
            # The MATERIAL's implied switches ride on this shape part regardless, because a
            # shape is split per material slot and the implication is per slot: the glass
            # slot of a window object is the one that should stop occluding shadow rays, not
            # its aluminium frame.
            visibility = {} if (use_shapegroup or is_instance or is_particle) \
                            else ray_visibility(b_object)
            if part_mat is not None:
                mat_id = material_id(part_mat, b_object)
                visibility.update(export_ctx.material_ray_visibility.get(mat_id, {}))
            params.update(visibility)

            built_parts.append((name, mesh_id, params))

        emissive = any('emitter' in p for _, _, p in built_parts)
        if use_shapegroup and emissive:
            emissive_instances[object_id] = [(name, params) for name, _, params in built_parts]
        elif use_shapegroup:
            for name, _, params in built_parts:
                # HSR: sanitized like every top-level key. Mitsuba's parser reserves '.' as
                # the object-path delimiter and REJECTS a key containing one -- and a
                # shapegroup's children are keys too. `data_add` sanitizes the outer name, so
                # a scene whose materials have Blender's usual '.001' suffixes exported fine
                # right up to `load_dict`, which failed on the nested key with a message
                # naming the parent.
                group[export_ctx.sanitize(name)] = params
            export_ctx.data_add(group, name=object_id)
        else:
            for name, mesh_id, params in built_parts:
                if export_ctx.export_ids:
                    export_ctx.data_add(params, name=mesh_id)
                else:
                    export_ctx.data_add(params)

    if object_id in emissive_instances:
        # One real copy of the geometry per placement. The PLY on disk is shared; only the
        # dict entry and its transform are per placement.
        for name, params in emissive_instances[object_id]:
            placed = dict(params)
            placed['to_world'] = export_ctx.transform_matrix(deg_instance.matrix_world)
            placed.update(ray_visibility(b_object))
            export_ctx.data_add(placed)
    elif is_instance or is_particle:
        params = {
            'type': 'instance',
            'shape': {
                'type': 'ref',
                'id': object_id
            },
            'to_world': export_ctx.transform_matrix(deg_instance.matrix_world)
        }
        params.update(ray_visibility(b_object))
        export_ctx.data_add(params)
