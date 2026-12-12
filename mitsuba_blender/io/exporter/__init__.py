from . import export_context, plugin_bundle
from ...convert.export import camera, hair, lights, mesh, world


def _render_visible_objects(b_scene):
    '''The set of objects reachable from the scene collection without crossing
    a collection whose `hide_render` is set.

    An object linked into two collections is rendered if EITHER route is open,
    which is what Blender does, so this is a union over paths rather than a
    per-object flag.'''
    visible = set()

    def walk(collection, hidden):
        hidden = hidden or collection.hide_render
        if not hidden:
            for ob in collection.objects:
                visible.add(ob)
        for child in collection.children:
            walk(child, hidden)

    walk(b_scene.collection, False)
    return visible


def _scene_losses(depsgraph):
    """Settings with measured effects in Cycles that have no exported equivalent."""
    scene = depsgraph.scene
    render = scene.render
    if render.use_motion_blur:
        yield ('motion_blur_dropped',
               f'Scene {scene.name!r} uses motion blur. The export freezes the current frame.')
    if render.use_border:
        yield ('render_border',
               f'Scene {scene.name!r} uses a render border. The export uses the full frame.')
    if render.film_transparent:
        yield ('film_transparent',
               f'Scene {scene.name!r} requests transparency. The export renders the background.')
    layer = getattr(depsgraph, 'view_layer', None)
    override = getattr(layer, 'material_override', None)
    if override is not None:
        yield ('material_override_dropped',
               f'View layer {layer.name!r} overrides the object materials with {override.name!r}. '
               'The export uses the object materials.')
    cycles = getattr(scene, 'cycles', None)
    if render.engine == 'CYCLES' and cycles is not None:
        limited = {name: getattr(cycles, name)
                   for name in ('diffuse_bounces', 'glossy_bounces', 'transmission_bounces')
                   if getattr(cycles, name) < cycles.max_bounces}
        if limited:
            yield ('per_lobe_bounces',
                   f'Cycles limits {limited} below its global budget of {cycles.max_bounces}. '
                   'The exported integrator uses only the global budget.')


class SceneConverter:
    '''
    Converts a blender scene to a Mitsuba-compatible dict.
    Either save it as an XML or load it as a scene.
    '''
    def __init__(self, render=False, *, fail_on_scene_loss=False):
        """Report known scene differences, optionally refusing them before conversion."""
        self.export_ctx = export_context.ExportContext()
        self.fail_on_scene_loss = fail_on_scene_loss
        self.export_ctx.render = render
        # Blender applies the display transform itself to render results
        self.export_ctx.bake_display_transform = not render
        # Objects Blender would actually RENDER, by COLLECTION visibility.
        # Filled in by scene_to_dict; None means "not computed", which
        # `_skip_instance` treats as "do not filter" so a caller driving the
        # converter piecemeal is not silently emptied.
        self.render_visible_objects = None

    def scene_to_dict(self, depsgraph, window_manager=None, use_selection=False, ignore_background=True):
        """
        Convert a Blender scene to a Mitsuba-compatible dict.

        Parameters
        ----------

        depsgraph : bpy.types.Depsgraph
            The evaluated dependency graph of the scene to export.
        window_manager : bpy.types.WindowManager, optional
            The window manager to update the progress bar. No progress is
            reported when omitted.
        use_selection : bool, optional
            Only export selected objects. Defaults to False.
        ignore_background : bool, optional
            Ignore the default background in Blender's world settings. Defaults to True.
        """
        for key, message in _scene_losses(depsgraph):
            self.export_ctx.report_scene_loss(key, message, self.fail_on_scene_loss)
        self.export_ctx.deg = depsgraph

        b_scene = depsgraph.scene #TODO: what if there are multiple scenes?
        if b_scene.render.engine == 'MITSUBA':
            integrator = b_scene.mitsuba.integrator_to_dict()
        else:
            # scene.cycles only exists while the Cycles addon is enabled
            cycles = getattr(b_scene, 'cycles', None)
            # HSR (ports 42384ee..f6a23d5): Cycles' bounce counters EXCLUDE the
            # first scattering event and Mitsuba's INCLUDE it, so the two do not
            # cross 1:1. Cycles at `max_bounces = B` permits the first hit with
            # its direct lighting plus B further scatters -- B+1 events -- while
            # Mitsuba at `max_depth = D` permits D-1. Hence D = B + 2.
            #
            # MEASURED, five matched pairs, in a closed grey box holding one
            # Lambertian and one area lamp, so nothing but the bounce budget CAN
            # differ (see fork commit f6a23d5 for the full record):
            #
            #   cy B=0 -> 0.081123   mi max_depth=2 -> 0.081112   (0.9999)
            #   cy B=1 -> 0.121094   mi max_depth=3 -> 0.121070   (0.9998)
            #   cy B=2 -> 0.141609   mi max_depth=4 -> 0.141582   (0.9998)
            #   cy B=3 -> 0.151914   mi max_depth=5 -> 0.151886   (0.9998)
            #   cy B=7 -> 0.161562   mi max_depth=9 -> 0.161534   (0.9998)
            #
            # The `+ 1` an earlier pass used is the half-fix: it measures the
            # same as no fix at all whenever a per-lobe counter is the binding
            # one. Only the pair moves the number. The per-lobe half of the
            # original commit is deliberately NOT ported -- it emitted
            # `diffuse_max_depth` / `glossy_max_depth` / `transmission_max_depth`,
            # which our own fork commit 0cb0dbf later removed again because the
            # fork's `path` integrator now refuses them by name.
            integrator = {
                'type': 'path',
                'max_depth': cycles.max_bounces + 2 if cycles else 12,
            }
            # Cycles' per-contribution clamps have the same semantics in
            # Mitsuba, a value of 0 disables them in both
            if cycles:
                for key in ('direct', 'indirect'):
                    value = getattr(cycles, f'sample_clamp_{key}')
                    if value > 0:
                        integrator[f'clamp_{key}'] = float(value)
        self.export_ctx.data_add(integrator)

        # HSR (ports 9e5bd4a): `hide_render` on the OBJECT is only HALF of
        # Blender's render visibility. A COLLECTION carries its own
        # `hide_render`, it applies to everything beneath it, and the depsgraph
        # walked below is the VIEWPORT one -- which still contains those
        # objects, because collection `hide_render` is a render-only switch. So
        # every render-hidden collection was exported as ordinary geometry.
        #
        # Not a corner case. Blender's own 4.1 splash scene keeps its boolean
        # MODIFIER OPERANDS -- solid boxes exactly filling every window and door
        # opening -- in a `Wall Booleans` collection with `hide_render = True`
        # while their own `hide_render` reads False. Cycles skips them; this
        # exporter shipped them and sealed the building. Measured on that scene
        # with materials flattened to one grey Lambertian so nothing else could
        # differ: mi/cy went 0.0002 -> 0.9897, with Cycles bit-identical at
        # 0.099593 either way. At `max_depth = 1` Mitsuba had been returning
        # EXACTLY 0.0 -- of ~8.3M camera rays, not one escaped to the sky.
        #
        # An object visible through ANY path is visible, matching Blender.
        self.render_visible_objects = _render_visible_objects(b_scene)

        world.export_world(self.export_ctx, b_scene.world, ignore_background)

        geometry = mesh.GeometryExporter(self.export_ctx)

        # First pass: cameras, lights, and a count of how often each mesh
        # data occurs (repeated data becomes a shapegroup with instances)
        progress_counter = 0
        for object_instance in depsgraph.object_instances:
            if window_manager is not None:
                window_manager.progress_update(progress_counter)
            progress_counter += 1

            if self._skip_instance(object_instance, use_selection):
                continue

            evaluated_obj = object_instance.object
            object_type = evaluated_obj.type
            if object_type in {'MESH', 'FONT', 'SURFACE', 'META'}:
                geometry.count_instance(object_instance)
            elif object_type == 'CAMERA':
                # When rendering inside blender, export only the active camera
                render = self.export_ctx.render
                if not render or evaluated_obj.name_full == b_scene.camera.name_full:
                    camera.export_camera(self.export_ctx, object_instance, b_scene)
            elif object_type == 'LIGHT':
                lights.export_light(self.export_ctx, object_instance)
            else:
                self.export_ctx.log("Object: %s of type '%s' is not supported!" % (evaluated_obj.name_full, object_type), 'WARN')

        # Second pass: convert the geometry. Evaluated objects may not be
        # kept alive across iteration steps, so each one is converted while
        # the iterator points at it.
        for object_instance in depsgraph.object_instances:
            if self._skip_instance(object_instance, use_selection, log=False):
                continue
            if object_instance.object.type in {'MESH', 'FONT', 'SURFACE', 'META'}:
                geometry.export_instance(object_instance)
                # Hair belongs to the object rather than to its mesh data, so
                # it is written once for the object itself and not for the
                # copies an instancer places
                if not object_instance.is_instance:
                    hair.export_hair(self.export_ctx, object_instance)

    def _skip_instance(self, object_instance, use_selection, log=True):
        if use_selection:
            #skip if it's not selected or if it's an instance and the parent object is not selected
            if not object_instance.is_instance and not object_instance.object.original.select_get():
                return True
            if (object_instance.is_instance and object_instance.object.parent
                and not object_instance.object.parent.original.select_get()):
                return True

        evaluated_obj = object_instance.object
        if evaluated_obj.hide_render or (object_instance.is_instance
            and evaluated_obj.parent and evaluated_obj.parent.original.hide_render):
            #ignore it since we don't want it rendered (TODO: hide_viewport)
            if log:
                self.export_ctx.log("Object: {} is hidden for render. Ignoring it.".format(evaluated_obj.name), 'INFO')
            return True

        # INSTANCES are deliberately exempt from the collection check. Hiding a
        # source collection and showing only its instances is the normal way to
        # use a collection instance, so applying the source's visibility to the
        # instances would drop exactly the geometry the user meant to see. Their
        # visibility comes from the instancer, checked just above via
        # `parent.original.hide_render`.
        if (self.render_visible_objects is not None
                and not object_instance.is_instance
                and evaluated_obj.original not in self.render_visible_objects):
            if log:
                self.export_ctx.log(
                    "Object: {} is in a collection hidden for render. Ignoring "
                    "it.".format(evaluated_obj.name), 'INFO')
            return True
        return False


    def _check_dict(self, d, path="root"):
        if d is None:
            raise ValueError(f"None at {path}")
        if isinstance(d, dict):
            for k, v in d.items():
                self._check_dict(v, f"{path}.{k}")
        elif isinstance(d, (list, tuple)):
            for i, v in enumerate(d):
                self._check_dict(v, f"{path}[{i}]")

    def dict_to_xml(self, filename):
        import os
        if os.environ.get("MITSUBA_BLENDER_DEBUG"):
            self._check_dict(self.export_ctx.scene_data)
        import mitsuba as mi
        # The shapes reference entries of the shared container, which is
        # only readable once its dictionary is in place
        self.export_ctx.finalize_packed()
        self.export_ctx.finalize_lights()
        config = mi.parser.ParserConfig(mi.variant())
        state = mi.parser.parse_dict(config, self.export_ctx.scene_data)
        # The scene ships the Python plugins it uses and imports them
        plugin_bundle.bundle_plugins(state, self.export_ctx.directory or os.path.dirname(filename))
        # Reorder the plugins so they are written in a legible order
        mi.parser.transform_reorder(config, state)
        # The exporter already placed the mesh container and the textures
        # in the output directory, matching the relative references in the dict.
        mi.parser.write_file(state, filename, True)

    def dict_to_scene(self):
        import mitsuba as mi
        self.export_ctx.finalize_packed()
        self.export_ctx.finalize_lights()
        # A resources entry resolves the relative file references against
        # the export directory; it must precede the entries that use them
        data = {'type': 'scene',
                'resources': {'type': 'resources',
                              'path': self.export_ctx.directory}}
        data.update(self.export_ctx.scene_data)
        return mi.load_dict(data)
