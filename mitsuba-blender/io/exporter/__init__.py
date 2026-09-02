import os

if "bpy" in locals():
    import importlib
    if "export_context" in locals():
        importlib.reload(export_context)
    if "materials" in locals():
        importlib.reload(materials)
    if "geometry" in locals():
        importlib.reload(geometry)
    if "lights" in locals():
        importlib.reload(lights)
    if "camera" in locals():
        importlib.reload(camera)
    if "validate" in locals():
        importlib.reload(validate)

import bpy

from . import export_context
from . import materials
from . import geometry
from . import hair
from . import lights
from . import camera
from . import validate

# HSR: Cycles features this exporter reads NOTHING of, reported where they are IN USE.
#
# Each of these changes the rendered image in Blender and has no counterpart in the exported
# scene, so leaving them unread is a silent divergence -- the class of defect the loss guard
# exists for. Every check below is CONDITIONAL on the feature actually being switched on: a
# check that fires on every scene trains the reader to whitelist its key, which then swallows
# the case that mattered.

# ParticleSettings.render_type values this exporter can express. 'NONE' draws nothing in
# Cycles either, so it is not a loss; everything else (hair strands, halos, ...) is geometry
# or splats that simply do not reach the exported scene.
SUPPORTED_PARTICLE_RENDER_TYPES = {'OBJECT', 'COLLECTION', 'NONE'}

# PATH is supported only for HAIR systems, which `hair.export_hair` turns into Mitsuba
# `linearcurve` shapes. A PATH system on an EMITTER particle system draws motion-blur streaks
# from the particle trail, which is a different object entirely and still has no counterpart.
SUPPORTED_PATH_PARTICLE_TYPES = {'HAIR'}


def _report_particle_losses(export_ctx, b_scene):
    """Particle systems whose render type is neither OBJECT nor COLLECTION.

    `scene_to_dict` handles those two by instancing the referenced object(s), and PATH HAIR
    now goes to `hair.export_hair` as Mitsuba curves. What is left -- HALO, LINE, and PATH on
    an EMITTER system -- still falls off the end of that if/elif with no else, so it would
    export as nothing at all with nothing in the log.

    Gated on the modifier's own render switch and on the object being renderable, so a
    disabled system -- which Cycles would not draw either -- is not reported.
    """
    for b_object in b_scene.objects:
        if b_object.hide_render:
            continue
        for modifier in b_object.modifiers:
            if modifier.type != 'PARTICLE_SYSTEM' or not modifier.show_render:
                continue
            settings = modifier.particle_system.settings
            render_type = settings.render_type
            if render_type in SUPPORTED_PARTICLE_RENDER_TYPES:
                continue
            if render_type == 'PATH' and settings.type in SUPPORTED_PATH_PARTICLE_TYPES:
                continue          # exported as curves; see `hair.py`
            export_ctx.log(
                "Object '%s': particle system '%s' renders as '%s' (%d particles), which "
                "this exporter cannot express -- only OBJECT and COLLECTION instancing is "
                "translated. Nothing of it will appear in the exported scene."
                % (b_object.name_full, modifier.particle_system.name, render_type,
                   settings.count),
                'WARN', key='particles_dropped')


def _report_scene_losses(export_ctx, b_scene, depsgraph):
    """Scene- and view-layer-wide switches that reach no part of the exported dict."""
    _report_particle_losses(export_ctx, b_scene)

    render = b_scene.render

    # MOTION BLUR. Nothing in this exporter reads `use_motion_blur`, and Mitsuba's `path`
    # integrator renders one instant of one frame -- there is no shutter to open. A scene
    # rendered with motion blur in Cycles and without it here differs everywhere something
    # moves, and differs in EXPOSURE too, since a blurred highlight spreads its energy.
    if render.use_motion_blur:
        export_ctx.log(
            "Scene '%s': motion blur is enabled (shutter %g), and the exported scene has no "
            "shutter interval -- every moving object will be rendered frozen at the current "
            "frame." % (b_scene.name, getattr(render, 'motion_blur_shutter', 0.0)),
            'WARN', key='motion_blur_dropped')

    # RENDER BORDER. Cycles renders only the border region (and, with crop, writes only that
    # region). `hdrfilm` has `crop_offset_*` / `crop_size_*`, but the two disagree about what
    # the UNRENDERED area contains and about what the file's dimensions are, so this is
    # reported rather than approximated.
    if render.use_border:
        export_ctx.log(
            "Scene '%s': a render border is set (x %g..%g, y %g..%g, crop=%s) and is not "
            "exported -- Mitsuba will render the full frame."
            % (b_scene.name, render.border_min_x, render.border_max_x,
               render.border_min_y, render.border_max_y, render.use_crop_to_border),
            'WARN', key='render_border')

    # TRANSPARENT FILM. Cycles leaves the world unshaded where a camera ray escapes and
    # writes alpha 0 there; Mitsuba's `hdrfilm` records the world's radiance instead, so the
    # background is drawn rather than cut out.
    if render.film_transparent:
        export_ctx.log(
            "Scene '%s': Film > Transparent is enabled. The exported scene renders the world "
            "background into the image instead of leaving it transparent." % b_scene.name,
            'WARN', key='film_transparent')

    # MATERIAL OVERRIDE. A view layer can replace every material in the scene with one, and
    # `materials.py` never sees the view layer -- so the override was ignored outright and
    # the scene exported with its real materials.
    view_layer = getattr(depsgraph, 'view_layer', None)
    override = getattr(view_layer, 'material_override', None) if view_layer else None
    if override is not None:
        export_ctx.log(
            "View layer '%s' overrides every material with '%s'. This exporter reads each "
            "object's own materials, so the exported scene is shaded with the materials the "
            "override replaces." % (view_layer.name, override.name),
            'WARN', key='material_override_dropped')

    # LAYER COLLECTION holdout / indirect-only. Blender puts these on the LAYER COLLECTION
    # (there is no `Object.indirect_only`), and they change what the objects underneath
    # contribute: a holdout punches a hole in the image, indirect-only removes them from
    # camera and direct light while keeping their bounce.
    if view_layer is not None:
        def _walk(layer_collection):
            flags = [n for n in ('holdout', 'indirect_only')
                     if getattr(layer_collection, n, False)]
            if flags:
                export_ctx.log(
                    "Collection '%s' is set %s on view layer '%s'. Neither has any "
                    "counterpart in the exported scene, so the objects under it will be "
                    "rendered as ordinary geometry."
                    % (layer_collection.name, ' and '.join(flags), view_layer.name),
                    'WARN', key='layer_collection_visibility_dropped')
            for child in layer_collection.children:
                _walk(child)
        _walk(view_layer.layer_collection)


def _report_object_visibility_losses(export_ctx, b_object):
    """`is_holdout` / `is_shadow_catcher`, for objects where Cycles acts on them.

    Called only from the geometry branch of the export loop. That gate is the point: these
    are properties of EVERY object in Blender's RNA, but Cycles applies them to geometry, and
    Blender's own 4.1 splash scene carries `is_shadow_catcher` on 23 LIGHT objects where it
    does nothing at all. Warning on those would be a false alarm on a scene that exports
    exactly, which is how a check gets whitelisted and stops working.
    """
    seen = export_ctx.__dict__.setdefault('_visibility_reported', set())
    flags = [n for n in ('is_holdout', 'is_shadow_catcher')
             if getattr(b_object, n, False)]
    if not flags:
        return
    key = b_object.name_full
    if key in seen:
        return
    seen.add(key)
    export_ctx.log(
        "Object '%s' is set %s. Mitsuba has no holdout or shadow-catcher shape, so it will "
        "be rendered as ordinary geometry." % (key, ' and '.join(flags)),
        'WARN', key='object_visibility_dropped')


class SceneConverter:
    '''
    Converts a blender scene to a Mitsuba-compatible dict.
    Either save it as an XML or load it as a scene.
    '''
    def __init__(self, render=False):
        self.export_ctx = export_context.ExportContext()
        self.render = render

    def scene_to_dict(self, depsgraph, window_manager, use_selection=False, ignore_background=True):
        """
        Convert a Blender scene to a Mitsuba-compatible dict.

        Parameters
        ----------

        depsgraph : bpy.types.Depsgraph
            The evaluated dependency graph of the scene to export.
        window_manager : bpy.types.WindowManager
            The window manager to update the progress bar.
        use_selection : bool, optional
            Only export selected objects. Defaults to False.
        ignore_background : bool, optional
            Ignore the default background in Blender's world settings. Defaults to True.
        """
        # Switch to object mode before exporting stuff, so everything is defined properly
        if bpy.ops.object.mode_set.poll():
            bpy.ops.object.mode_set(mode='OBJECT')

        #depsgraph = context.evaluated_depsgraph_get()
        self.export_ctx.deg = depsgraph

        b_scene = depsgraph.scene #TODO: what if there are multiple scenes?
        if b_scene.render.engine == 'MITSUBA':
            integrator = getattr(b_scene.mitsuba.available_integrators,b_scene.mitsuba.active_integrator).to_dict()
        else:
            # HSR: Cycles' `max_bounces` counts SCATTERING EVENTS; Mitsuba's `max_depth`
            # counts PATH VERTICES, and `max_depth = 1` renders only directly visible
            # emitters (`src/integrators/path.cpp`). So the two differ by one and the
            # exported scene was one bounce short of the Blender scene at every setting.
            #
            # The two also disagree about TRANSPARENT interactions. Cycles budgets those
            # separately (`transparent_max_bounces`); `path.cpp` used to charge them to
            # `max_depth` like any other vertex -- and this exporter puts a `null` BSDF on
            # every area light's shape, so that budget got spent on light-panel geometry.
            #
            # Adding the two budgets together was the previous workaround here, defended on
            # the grounds that it "cannot make the image darker". True, and beside the point:
            # it makes it BRIGHTER. Measured on Blender's 4.1 splash scene with every material
            # replaced by one Lambertian grey -- so that nothing but the bounce budget could
            # differ -- Mitsuba came out 20% ABOVE Cycles, because on a high-albedo interior
            # the paths that meet no transparent surface simply spend the extra allowance on
            # real bounces. A budget that is wrong in a known direction is still wrong.
            #
            # `path` now carries Cycles' own two-counter model, so the mapping is direct:
            # `max_depth` is the scattering budget (+1 for Mitsuba counting VERTICES where
            # Cycles counts EVENTS), and `transparent_max_depth` is the null-crossing budget.
            # And Cycles does not have ONE bounce limit, it has five. `path` carries the
            # transparent one (a null crossing is not a scattering event); the per-lobe
            # three (diffuse/glossy/transmission) were REMOVED from `path` on 2026-09-02
            # as nonphysical variance controls and are deliberately NOT exported -- see
            # the binding-budget warning below, which fires exactly when that matters
            # (Blender's own defaults bind: `max_bounces` 12, diffuse/glossy 4).
            #
            # `volume_bounces` is the one with no counterpart, and it needs none: `path` has
            # no volumetric scattering, so a volume budget has no event to count. That is not
            # a silent drop, because the thing it would budget cannot reach here -- a linked
            # Volume socket on a material or on the world is refused where it is WRITTEN, in
            # `materials.py`. Refusing on the SETTING instead would reject Blender's own 4.1
            # splash scene, which carries `volume_bounces = 12` and not one volume shader:
            # inert in Cycles, and exactly reproducible here.
            cy = b_scene.cycles
            # Cycles' per-lobe budgets (diffuse/glossy/transmission_bounces) are NOT
            # exported: `path` removed them on 2026-09-02 as nonphysical variance
            # controls (it now REFUSES the keys by name). A scene whose per-lobe budget
            # binds therefore renders MORE transport here than in Cycles -- and Blender's
            # factory defaults bind (diffuse/glossy 4 against max_bounces 12), so this is
            # the common case, not a corner. Say so where the scene author can hear it;
            # the remedy is to raise the scene's per-lobe bounces to max_bounces.
            _lobes = {'diffuse_bounces': int(cy.diffuse_bounces),
                      'glossy_bounces': int(cy.glossy_bounces),
                      'transmission_bounces': int(cy.transmission_bounces)}
            _binding = {k: v for k, v in _lobes.items() if v < int(cy.max_bounces)}
            if _binding:
                self.export_ctx.log(
                    'Cycles per-lobe bounce budgets are not replicated in Mitsuba '
                    '(removed as nonphysical). These settings bind, so Cycles truncates '
                    'transport that Mitsuba renders in full: %s (max_bounces = %d). '
                    'For parity, raise them to max_bounces.'
                    % (_binding, int(cy.max_bounces)), 'WARN', key='per_lobe_bounces')
            integrator = {
                'type': 'path',
                # MEASURED, five matched pairs, in a closed grey box with one area lamp --
                # the whole scene is a cube, a Lambertian and a lamp, so nothing but the
                # bounce budget can differ. Cycles at max_bounces = B equals Mitsuba at
                # max_depth = B + 2 (NOT B + 1). (Measured while the per-lobe budgets
                # still existed, at Cycles value + 1 -- in an all-diffuse box the diffuse
                # budget and `max_depth` truncate the same walk at the same vertex, so
                # B + 2 stands on its own now that the per-lobe budgets are gone.):
                #
                #   cy B=0 -> 0.081123   mi max_depth=2 -> 0.081112   (0.9999)
                #   cy B=1 -> 0.121094   mi max_depth=3 -> 0.121070   (0.9998)
                #   cy B=2 -> 0.141609   mi max_depth=4 -> 0.141582   (0.9998)
                #   cy B=3 -> 0.151914   mi max_depth=5 -> 0.151886   (0.9998)
                #   cy B=7 -> 0.161562   mi max_depth=9 -> 0.161534   (0.9998)
                #
                # ONE PRINCIPLE, not two ad-hoc offsets: CYCLES' BOUNCE COUNTERS EXCLUDE THE
                # FIRST SCATTERING EVENT AND MITSUBA'S INCLUDE IT. Cycles' `max_bounces = B`
                # permits the first hit with its direct lighting plus B further scatters,
                # i.e. B+1 events; Mitsuba's `max_depth = D` permits D-1. Setting
                # D - 1 = B + 1 gives D = B + 2. (The since-removed per-lobe budgets
                # needed the same one extra event, hence the +1 they carried.)
                #
                # That +1 was safe at the bottom of the range because `path.cpp` documented
                # the per-lobe counters as compared AFTER incrementing, "so a budget of 0 and
                # a budget of 1 both permit exactly one bounce of that kind" -- so at Cycles
                # `bounces = 0` the old 1:1 mapping and this one agree, which is why the
                # error only shows up once a scene needs indirect light.
                #
                # The reason `max_depth` needs TWO where the per-lobe budgets need one:
                # Cycles' `max_bounces = 0` ALREADY renders direct lighting -- one
                # scattering event -- whereas Mitsuba's `max_depth = 1` renders only
                # directly visible emitters and returns an exactly black image for a scene
                # whose lamp is out of frame (measured: 0.000000). So the camera vertex
                # costs one, and the event/vertex difference costs another.
                #
                # BOTH halves are load-bearing and neither works alone, which is why this
                # went unnoticed: patched independently at B=1, `max_depth + 1` alone gives
                # 0.6698 and the per-lobe `+1` alone gives 0.6698 -- identical to no patch
                # at all, because whichever counter is left short becomes the binding one.
                # Only together do they give 0.9998. A previous pass added +1 to `max_depth`
                # and stopped there, which is exactly the half-fix that measures as no fix.
                #
                # What this cost: every exported scene rendered ONE BOUNCE SHORT. The size
                # of the error is a function of DEPTH, and the furnace figures above are the
                # only ones that measure it: at B=1 the ratio is 0.6698 without the fix and
                # 0.9998 with it, and the gap closes as B grows, because two extra vertices
                # on top of many matter less and less.
                #
                # CONFIRMED ON A REAL SCENE, not just the furnace. Blender's 4.1 splash
                # scene, envmap-lit arm, same harness and seed, before -> after:
                #
                #   B     mi before   mi after    cy (both)    ratio before -> after
                #   1     0.053338    0.086230    0.021405     2.4918 -> ~4.03
                #   2     0.086206    0.110290    0.120600     0.7144 -> 0.9145
                #   4     0.125360    0.136295    0.180580     0.6945 -> 0.7548
                #   32    0.176911    0.176881    0.238822     0.7366 -> 0.7406
                #
                # Cycles moved by at most 0.06% in every arm, so all of the motion is
                # Mitsuba-side, and it decays monotonically with depth (+61.7%, +27.9%,
                # +8.7%, +0.02%) -- which is the signature the mechanism predicts, since two
                # extra vertices on top of many matter less and less.
                #
                # The sharpest check is an identity nobody designed: AFTER the fix, B=1
                # gives max_depth 3 / lobes 2, which is exactly the integrator BEFORE the fix
                # at B=2. Measured 0.086230 against 0.086206 -- 0.03%. This change is
                # precisely a one-step shift along the depth ladder, which is what it claims.
                #
                # SCOPE, so this is not over-credited: at B=32 the fix is a NO-OP (0.017%,
                # under that scene's ~0.5% noise floor). The 26% deficit the envmap-lit arm
                # still shows there is NOT this bug and remains unexplained. Nor is B=1's
                # over-brightness: at B=1 the harness also sets transparent_max_bounces=1,
                # and this scene's windows are `null`-BSDF panes, so Cycles cannot get light
                # through them while Mitsuba can -- which points at the ONE counter below
                # that is still left 1:1 and untested. An earlier draft of this comment
                # credited the B=32 deficit to this fix and mis-attributed the furnace's
                # 0.6698 to the splash scene; both were wrong.
                'max_depth': int(cy.max_bounces) + 2,
                # 1:1, and no longer a guess -- SETTLED FROM CYCLES' SOURCE, which turns
                # out to be the one place the "+1 everywhere" pattern deliberately stops.
                # Blender 5.2 `intern/cycles/scene/integrator.cpp` stores every OTHER budget
                # plus one ("Plus one so that a bounce of 0 indicates no global illumination,
                # only direct illumination" -- max_bounce, and the four per-lobe counters),
                # and then, alone:
                #
                #     /* Unlike other type of bounces, 0 transparent bounce means there is
                #        no transparent bounce in the scene. */
                #     kintegrator->transparent_max_bounce = transparent_max_bounce;
                #
                # `kernel/integrator/path_state.h` increments and compares `>=` against that
                # verbatim value, which is exactly what `path.cpp` does with
                # `transparent_max_depth` -- so passing it through unchanged reproduces the
                # kernel's own number, and a +1 here WOULD have been the invented one.
                # (Cycles carries its own FIXME there about `transparent_max_bounce == 0`
                # while `transparent_bounce` is already 1; that quirk belongs to this counter
                # alone and must not be generalised to the lobe budgets, which is precisely
                # what `path.cpp`'s doc comment used to do.)
                #
                # This does NOT clear the B=1 over-brightness noted above; it removes the
                # mapping as its explanation. (A post-exhaustion divergence used to live
                # here too: `path.cpp`'s since-removed lobe budgets stopped at the first
                # surface of either kind where Cycles' `TERMINATE_AFTER_TRANSPARENT` keeps
                # crossing null surfaces until an opaque one. With the lobe budgets gone,
                # the surviving transparent budget's `TERMINATE_ON_NEXT_SURFACE` semantics
                # match Cycles'. A furnace case with a Transparent BSDF between lamp and
                # wall is still what settles the B=1 question.)
                'transparent_max_depth': int(getattr(cy, 'transparent_max_bounces', 0)),
                # Cycles' per-sample radiance clamp, which Blender ships ON:
                # `sample_clamp_indirect` is 10.0 in a factory-default scene. It is a
                # deliberately BIASED firefly filter, so ignoring it does not compare
                # against a noisier version of the same estimator -- it compares against a
                # different one. These are Blender's UI values; the `path` integrator
                # applies Cycles' own factor of three to the L1 sum, and treats 0 as off.
                'clamp_direct': float(cy.sample_clamp_direct),
                'clamp_indirect': float(cy.sample_clamp_indirect),
                # Filter Glossy (`cycles.blur_glossy`), 1.0 in a factory-default scene.
                # Cycles widens a microfacet lobe when the path that reached it was
                # improbable, which visibly softens indirect glossy reflections and
                # caustics; a scene exported without it is a different estimator, not a
                # noisier one. `path` takes the UI value and inverts it internally, the
                # same way `scene/integrator.cpp` does.
                'blur_glossy': float(cy.blur_glossy),
            }
        self.export_ctx.data_add(integrator)

        materials.export_world(self.export_ctx, b_scene.world, ignore_background)

        _report_scene_losses(self.export_ctx, b_scene, depsgraph)

        # Establish list of particle objects
        particles = []
        for particle_sys in bpy.data.particles:
            if particle_sys.render_type == 'OBJECT':
                particles.append(particle_sys.instance_object.name)
            elif particle_sys.render_type == 'COLLECTION':
                for obj in particle_sys.instance_collection.objects:
                    particles.append(obj.name)

        # HSR: which objects would Blender actually RENDER, by collection visibility. An
        # object is render-visible when at least one path from the scene collection down to
        # it has `hide_render` clear the whole way -- an object linked into two collections
        # is rendered if either route is open.
        #
        # INSTANCES are deliberately not subject to this. Hiding the source collection and
        # showing only its instances is the normal way to use a collection instance, so
        # applying the source's visibility to the instances would drop exactly the geometry
        # the user meant to see. Their visibility comes from the instancer, which is checked
        # above via `parent.original.hide_render`.
        render_visible_objects = set()

        def _collect_render_visible(collection, hidden):
            hidden = hidden or collection.hide_render
            if not hidden:
                for ob in collection.objects:
                    render_visible_objects.add(ob)
            for child in collection.children:
                _collect_render_visible(child, hidden)

        _collect_render_visible(b_scene.collection, False)

        progress_counter = 0
        # Main export loop
        for object_instance in depsgraph.object_instances:
            window_manager.progress_update(progress_counter)
            progress_counter += 1

            if use_selection:
                #skip if it's not selected or if it's an instance and the parent object is not selected
                if not object_instance.is_instance and not object_instance.object.original.select_get():
                    continue
                if (object_instance.is_instance and object_instance.object.parent
                    and not object_instance.object.parent.original.select_get()):
                    continue

            evaluated_obj = object_instance.object
            object_type = evaluated_obj.type
            #type: enum in [‘MESH’, ‘CURVE’, ‘SURFACE’, ‘META’, ‘FONT’, ‘ARMATURE’, ‘LATTICE’, ‘EMPTY’, ‘GPENCIL’, ‘CAMERA’, ‘LIGHT’, ‘SPEAKER’, ‘LIGHT_PROBE’], default ‘EMPTY’, (readonly)
            if evaluated_obj.hide_render or (object_instance.is_instance
                and evaluated_obj.parent and evaluated_obj.parent.original.hide_render):
                self.export_ctx.log("Object: {} is hidden for render. Ignoring it.".format(evaluated_obj.name), 'INFO')
                continue#ignore it since we don't want it rendered (TODO: hide_viewport)
            # HSR: `hide_render` on the OBJECT is only half of Blender's render visibility.
            # A COLLECTION carries its own `hide_render`, it applies to everything beneath it,
            # and the depsgraph walked here is the VIEWPORT one -- which still contains those
            # objects, because collection `hide_render` is a render-only switch. So every
            # render-hidden collection was being exported as ordinary geometry.
            #
            # This is not a corner case. Blender's own 4.1 splash scene keeps its Boolean
            # MODIFIER OPERANDS in a `Wall Booleans` collection with `hide_render = True`:
            # solid boxes that exactly fill every window and door opening. Cycles skips them
            # and renders a lit room; this exporter shipped them and sealed the building.
            # Measured on the world-lit split with materials flattened to one grey Lambertian
            # so nothing else could differ: Mitsuba/Cycles went from 0.0002 to 0.9897, with
            # Cycles bit-identical at 0.099593 either way -- it never rendered them at all.
            #
            # That factor is CONFIGURATION-SPECIFIC and this is the arm where it is largest.
            # Light this same scene by its own 23 interior lamps instead of by the sky and the
            # slabs are worth about 0.7%, because then the windows are not the aperture the
            # light arrives through -- they are just more grey surface, and they add nearly the
            # same amount to both renderers. Same defect, four orders of magnitude apart. Which
            # is why it is fixed unconditionally here rather than put behind an opt-in: how much
            # it costs is a property of the lighting, not of the bug.
            # At `max_depth = 1` Mitsuba had been returning EXACTLY 0.0: of ~8.3M camera rays,
            # not one escaped to the sky.
            if not object_instance.is_instance and \
                    evaluated_obj.original not in render_visible_objects:
                self.export_ctx.log(
                    "Object: {} is in a collection hidden for render. Ignoring it.".format(
                        evaluated_obj.name), 'INFO')
                continue
            if object_type in {'MESH', 'FONT', 'SURFACE', 'META'}:
                _report_object_visibility_losses(self.export_ctx, evaluated_obj)
                geometry.export_object(object_instance, self.export_ctx, evaluated_obj.name in particles)
                # HAIR. Written per OBJECT, not per instance: `co_hair` reports world-space
                # points for the object's own placement, so a second placement of the same
                # object would need its own evaluation. Refused rather than exported once and
                # left in the wrong place.
                if object_instance.is_instance:
                    if any(m.type == 'PARTICLE_SYSTEM' and m.show_render
                           and m.particle_system.settings.render_type == 'PATH'
                           for m in evaluated_obj.modifiers):
                        self.export_ctx.log(
                            "Object '%s' carries hair AND is instanced. `co_hair` reports one "
                            "placement's world-space points, so the other placements would get "
                            "this one's strands." % evaluated_obj.name_full,
                            'WARN', key='instanced_hair')
                else:
                    hair.export_hair(object_instance, self.export_ctx, b_scene)
            elif object_type == 'CAMERA':
                # When rendering inside blender, export only the active camera
                if (self.render and evaluated_obj.name_full == b_scene.camera.name_full) or not self.render:
                    camera.export_camera(object_instance, b_scene, self.export_ctx)
            elif object_type == 'LIGHT':
                lights.export_light(object_instance, self.export_ctx)
            elif object_type in {'EMPTY', 'ARMATURE', 'LATTICE', 'SPEAKER', 'LIGHT_PROBE'}:
                # HSR: these types PUT NO SURFACE IN THE IMAGE, so skipping them is not a
                # loss and must not be logged as one -- an `object_dropped` that fires on
                # every rig and every collection-instance empty trains the reader to set
                # MITSUBA_BLENDER_ALLOW_LOSS=object_dropped, which then swallows the drops
                # that ARE real. Blender 4.1's splash scene has such an empty ('Wire bar
                # stool') and could not be exported at all because of this.
                # An EMPTY that instances a collection is still covered: this loop walks
                # `depsgraph.object_instances`, which yields every dupli-generated object as
                # its own entry with `is_instance` set, so the instanced geometry arrives
                # through the MESH branch above and only the transform holder is skipped.
                self.export_ctx.log("Object: %s of type '%s' renders nothing; skipping."
                                    % (evaluated_obj.name_full, object_type), 'INFO')
            else:
                self.export_ctx.log("Object: %s of type '%s' is not supported!" % (evaluated_obj.name_full, object_type), 'WARN', key='object_dropped')

        # Every converter above is careful about the plugin IT builds; until now nothing
        # looked at the RESULT. That gap is not hypothetical: two mirrored area lamps in
        # Blender's own 4.1 splash scene exported with NEGATIVE radiance, passed every
        # per-converter check, loaded, rendered, and SUBTRACTED light from the image -- and
        # were found only because a debugging dump happened to print the emitter table with a
        # minus sign in it. This is the pass that would have caught it without the accident.
        # It runs LAST, on the finished dict, and refuses anything physically meaningless.
        # What it checks, what it deliberately does not, and why: `validate.py`.
        validate.validate_scene_dict(self.export_ctx.scene_data, self.export_ctx.log)

    def dict_to_xml(self, filename):
        import mitsuba as mi
        config = mi.parser.ParserConfig(mi.variant())
        state = mi.parser.parse_dict(config, self.export_ctx.scene_data)
        # Reorder the plugins so they are written in a legible order
        mi.parser.transform_reorder(config, state)
        # Place files in convenient subfolders (e.g. textures, meshes, etc.)
        output_dir = os.path.dirname(filename)
        mi.parser.transform_relocate(config, state, output_dir)
        mi.parser.write_file(state, filename, True)

    def dict_to_scene(self):
        from mitsuba import load_dict
        return load_dict(self.export_ctx.scene_data)
