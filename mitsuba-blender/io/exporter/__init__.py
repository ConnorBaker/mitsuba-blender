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
from . import lights
from . import camera
from . import validate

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
            # And Cycles does not have ONE bounce limit, it has five. Exporting only
            # `max_bounces` dropped four of them without a word, which at Blender's own
            # defaults is not a corner case: `max_bounces` is 12 while `diffuse_bounces` and
            # `glossy_bounces` are 4, so on a typical interior the limit that actually binds
            # is one of the ones that used to be dropped. `path` now carries all of them.
            #
            # `volume_bounces` is the one with no counterpart, and it needs none: `path` has
            # no volumetric scattering, so a volume budget has no event to count. That is not
            # a silent drop, because the thing it would budget cannot reach here -- a linked
            # Volume socket on a material or on the world is refused where it is WRITTEN, in
            # `materials.py`. Refusing on the SETTING instead would reject Blender's own 4.1
            # splash scene, which carries `volume_bounces = 12` and not one volume shader:
            # inert in Cycles, and exactly reproducible here.
            cy = b_scene.cycles
            integrator = {
                'type': 'path',
                'max_depth': int(cy.max_bounces) + 1,
                'transparent_max_depth': int(getattr(cy, 'transparent_max_bounces', 0)),
                'diffuse_max_depth': int(cy.diffuse_bounces),
                'glossy_max_depth': int(cy.glossy_bounces),
                'transmission_max_depth': int(cy.transmission_bounces),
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
                geometry.export_object(object_instance, self.export_ctx, evaluated_obj.name in particles)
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
