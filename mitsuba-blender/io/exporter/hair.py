"""PATH particle systems (hair) as Mitsuba curves.

`scene_to_dict` instances OBJECT and COLLECTION particle systems and falls off the end of
that if/elif for PATH, HALO and LINE with no else, so a groomed carpet or a haired character
exported as bare geometry. Blender's own 4.1 splash scene has two 10,000-strand PATH systems
on the living-room carpet, and with them missing Mitsuba renders a flat floor where Cycles
renders fibres -- measured 1.63x and 1.50x too BRIGHT in the two 256x256 blocks that cover it,
because a flat diffuse floor does not self-shadow the way a pile of strands does.

Every rule below is Cycles' own, from `intern/cycles/blender/curves.cpp` in the SAME Blender
this exporter runs inside (`ObtainCacheParticleData` and the export loop underneath it).
Reproducing them is what makes the two engines draw the same strands; guessing any one of
them produces curves of the right shape and the wrong thickness, which then looks like a
shading difference forever after.
"""

import os

import numpy as np

from .materials import export_material, material_id, material_needs_generated


# Cycles: `if (b_part->ren_as == PART_DRAW_PATH) && (b_part->type == PART_HAIR)`. Anything
# else either already exports (OBJECT / COLLECTION instancing) or is refused elsewhere.
def _is_hair_path(settings):
    return settings.render_type == 'PATH' and settings.type == 'HAIR'


def _shape_radius(shape, root, tip, time):
    """Cycles' `shaperadius()`, verbatim.

        radius = 1 - time
        shape < 0 : radius **= 1 + shape
        shape > 0 : radius **= 1 / (1 - shape)
        return radius * (root - tip) + tip
    """
    radius = 1.0 - time
    if shape != 0.0:
        if shape < 0.0:
            radius = radius ** (1.0 + shape)
        else:
            radius = radius ** (1.0 / (1.0 - shape))
    return radius * (root - tip) + tip


def _strand_range(psys, settings):
    """Which strands Cycles actually draws, and how many.

    Cycles:

        totcurves = totchild
        if (childtype == 0 || totchild == 0) totcurves += totparts
        pa_no = (childtype != 0 && totchild != 0) ? totparts : 0
        for (; pa_no < totparts + totchild; pa_no++)

    i.e. when a system HAS children, the parents are not drawn at all -- only the children
    are. Exporting parents too would double-draw the carpet, and exporting only parents would
    miss 15/16 of it: this system has 10,000 parents and 150,000 children.
    """
    totparts = len(psys.particles)
    totchild = len(psys.child_particles)
    has_children = settings.child_type != 'NONE' and totchild != 0
    first = totparts if has_children else 0
    return first, totparts + totchild


def _points_per_strand(settings):
    """Cycles: `ren_step = (1 << b_part->ren_step) + 1`, plus spiral kink's extra steps."""
    n = (1 << int(settings.render_step)) + 1
    if getattr(settings, 'kink', 'NO') == 'SPIRAL':
        n += int(getattr(settings, 'kink_extra_steps', 0))
    return n


def _uniform_scale(b_object):
    """The object scale the curve radii must be multiplied by, or a refusal.

    Cycles keeps hair in OBJECT space and lets the object transform scale both the positions
    and the radii. Mitsuba's curve radii are explicitly invariant to `to_world` ("Note that
    the control points' raddii are invariant to this transformation!"), so the scale has to be
    folded into the radius here -- and a NON-uniform scale cannot be, because a tube of one
    radius does not have one radius after it. Refused rather than approximated.
    """
    sx, sy, sz = b_object.matrix_world.to_scale()
    if max(abs(sx - sy), abs(sy - sz), abs(sx - sz)) > 1e-6 * max(abs(sx), abs(sy), abs(sz), 1.0):
        raise NotImplementedError(
            "Object '%s' carries hair and has a NON-UNIFORM scale (%g, %g, %g). Mitsuba's "
            "curve radii are invariant to `to_world`, so a non-uniform scale cannot be "
            "expressed: the strands would be the wrong thickness in two of three axes."
            % (b_object.name_full, sx, sy, sz))
    return float(sx)


def _report_curve_shape(export_ctx, b_scene, b_object):
    """Cycles' curve primitive is not always the tube Mitsuba draws.

    `scene.cycles_curves.shape` (default `RIBBONS`):

      * RIBBONS      -- a flat, camera-facing ribbon with normals bent as if it were a
                        cylinder. Cheap, and NOT a tube: from any direction other than the
                        camera's it presents a sheet, so it shadows and bounces differently.
      * THICK        -- a circular tube, but with CARDINAL (Catmull-Rom) interpolation between
                        control points, so the centreline is curved where `linearcurve`'s is
                        straight.
      * THICK_LINEAR -- a circular tube with linear interpolation. This is exactly
                        `linearcurve`, and is the one case with nothing to report.
    """
    curves = getattr(b_scene, 'cycles_curves', None)
    shape = getattr(curves, 'shape', None) if curves is not None else None
    if shape == 'THICK_LINEAR':
        return
    export_ctx.log(
        "Object '%s' carries hair and this scene renders curves as '%s'. Mitsuba's "
        "`linearcurve` is a round tube with linear interpolation, which is Cycles' "
        "'THICK_LINEAR' and not this -- a ribbon is a flat sheet to every ray that is not a "
        "camera ray, and 'THICK' curves the centreline between control points. The strands "
        "will be in the right places with the right radii and the wrong cross-section."
        % (b_object.name_full, shape),
        'WARN', key='hair_curve_shape')


def _hair_material(export_ctx, b_object, settings):
    """Cycles: `shader = clamp(b_part->omat - 1, 0, used_shaders.size() - 1)`.

    The hair takes the slot named by the PARTICLE SETTINGS, which is 1-based and need not be
    the object's first material.
    """
    slots = b_object.material_slots
    if len(slots) == 0:
        return None
    index = int(getattr(settings, 'material', 1)) - 1
    index = max(0, min(index, len(slots) - 1))
    return slots[index].material


def _write_curve_file(path, points, n_points_per_strand):
    """Mitsuba's curve text format: `x y z radius` per line, a blank line between curves."""
    blocks = points.reshape(-1, n_points_per_strand, 4)
    out = []
    for block in blocks:
        out.append('\n'.join('%.7g %.7g %.7g %.7g' % (p[0], p[1], p[2], p[3]) for p in block))
    with open(path, 'w') as f:
        f.write('\n\n'.join(out))
        f.write('\n')


def export_hair(deg_instance, export_ctx, b_scene):
    """Every PATH hair system on this object, as one `linearcurve` shape each.

    Returns the number of systems exported. Called for its side effect on the scene dict.
    """
    b_object = deg_instance.object
    exported = export_ctx.__dict__.setdefault('_hair_exported', set())
    n = 0

    for modifier in b_object.modifiers:
        if modifier.type != 'PARTICLE_SYSTEM' or not modifier.show_render:
            continue
        psys = modifier.particle_system
        settings = psys.settings
        if not _is_hair_path(settings):
            continue

        key = (b_object.name_full, psys.name)
        if key in exported:
            continue

        first, end = _strand_range(psys, settings)
        n_strands = end - first
        n_points = _points_per_strand(settings)
        if n_strands <= 0 or n_points < 2:
            # Cycles draws nothing here either (`if (totcurves == 0) continue;`), so this is
            # not a loss. Recorded rather than skipped in silence so an empty system is
            # distinguishable from one that was never looked at.
            export_ctx.log(
                "Object '%s': particle system '%s' resolves to %d strand(s) of %d point(s); "
                "Cycles draws nothing for it either." % (b_object.name_full, psys.name,
                                                         n_strands, n_points),
                'INFO')
            exported.add(key)
            continue

        _report_curve_shape(export_ctx, b_scene, b_object)
        scale = _uniform_scale(b_object)

        # Cycles' radius, in object space, scaled into world space here because the positions
        # below are world-space. `radius = rad_scale * 0.5; root = radius * rad_root;
        # tip = radius * rad_tip`.
        half = float(settings.radius_scale) * 0.5 * scale
        root_r = half * float(settings.root_radius)
        tip_r = half * float(settings.tip_radius)
        shape = float(settings.shape)
        close_tip = bool(settings.use_close_tip)

        points = np.empty((n_strands * n_points, 4), dtype=np.float64)
        row = 0
        for pa_no in range(first, end):
            # `BKE_particle_co_hair` returns WORLD space; Cycles then converts to object
            # space and lengths are measured there. `time` is a RATIO of those lengths, and
            # the object transform is a uniform scale plus a rigid motion (anything else was
            # refused above), so measuring here in world space gives the identical ratio.
            co = [psys.co_hair(b_object, particle_no=pa_no, step=s) for s in range(n_points)]
            lengths = np.empty(n_points, dtype=np.float64)
            lengths[0] = 0.0
            total = 0.0
            for s in range(1, n_points):
                a, b = co[s - 1], co[s]
                total += ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
                lengths[s] = total
            for s in range(n_points):
                t = (lengths[s] / total) if total > 0.0 else 0.0
                r = _shape_radius(shape, root_r, tip_r, t)
                if close_tip and s == n_points - 1:
                    r = 0.0
                points[row] = (co[s][0], co[s][1], co[s][2], r)
                row += 1
        assert row == points.shape[0], (row, points.shape)

        rel_folder = export_ctx.subfolders['shape']
        folder = os.path.join(export_ctx.directory, *rel_folder.split('/'))
        if not os.path.isdir(folder):
            os.makedirs(folder)
        name = '%s-%s-hair' % (b_object.name_full, psys.name)
        name = name.replace('/', '_').replace(' ', '_')
        filename = '%s/%s.txt' % (rel_folder, name)
        _write_curve_file(os.path.join(folder, '%s.txt' % name), points, n_points)

        params = {'type': 'linearcurve', 'filename': filename}
        material = _hair_material(export_ctx, b_object, settings)

        # GENERATED IS NOT EXPRESSIBLE ON A CURVE, and this is the one place it has to be
        # said out loud. Cycles gives hair a Generated coordinate that is constant along each
        # strand -- `generated[i] = first_key_position * size - loc`, one value per CURVE
        # (`intern/cycles/blender/curves.cpp`) -- while the mesh version is per VERTEX and is
        # baked into the PLY by `geometry.generated_attribute`. Mitsuba's `linearcurve`
        # carries no attribute buffer at all (the base `Shape::has_attribute` returns false
        # for it), so there is nowhere to put either form. A material that reads Generated
        # would therefore fail INSIDE the renderer, on an unknown attribute name, which is
        # the wrong place to find out.
        if material is not None and material_needs_generated(material):
            export_ctx.log(
                "Object '%s': the hair on particle system '%s' is shaded by '%s', which reads "
                "the Generated texture coordinate. Cycles gives each strand one Generated "
                "value taken from its root; Mitsuba's curves carry no attributes, so there is "
                "nowhere to put it. The strands are exported with this exporter's "
                "`default-bsdf` instead -- right geometry, stand-in shading."
                % (b_object.name_full, psys.name, material.name),
                'WARN', key='hair_generated_coordinate')
            material = None

        if material is not None:
            # `export_material` re-converts the node graph BEFORE it checks whether the
            # material is already in the dict, and an object-space Texture Coordinate is
            # refused outside an object export -- so the window has to be open here even
            # though `export_object` has already closed its own.
            export_ctx.set_object_space(b_object, b_object.data, shared=False)
            try:
                export_material(export_ctx, material, b_object)
            finally:
                export_ctx.clear_object_space()
            params['bsdf'] = export_ctx.create_ref(material_id(material, b_object))
        else:
            if not export_ctx.data_get('default-bsdf'):
                export_ctx.data_add({'type': 'twosided', 'id': 'default-bsdf',
                                     'bsdf': {'type': 'diffuse'}})
            params['bsdf'] = export_ctx.create_ref('default-bsdf')

        export_ctx.data_add(params, name='hair-%s' % name if export_ctx.export_ids else '')
        export_ctx.log(
            "Object '%s': particle system '%s' exported as %d curve(s) of %d control "
            "point(s), radius %g..%g m%s."
            % (b_object.name_full, psys.name, n_strands, n_points, root_r, tip_r,
               ' (tip closed)' if close_tip else ''), 'INFO')
        exported.add(key)
        n += 1

    return n
