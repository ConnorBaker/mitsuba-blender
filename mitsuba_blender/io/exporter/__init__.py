from contextlib import contextmanager

from . import export_context, plugin_bundle
from ...convert.export import camera, hair, lights, media, mesh, native_curves, placement_holdout, pointcloud, world
from ...convert.export.region import RenderRegion
from ...convert.export.integrator import convert_integrator
from ...convert.export.motion import sample_motion
from ...convert.export._placement import Bindings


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


def _uses_viewport_output(tree, checked):
    if tree is None or tree in checked:
        return False
    checked.add(tree)
    pending = [node for node in tree.nodes
               if node.type == 'GROUP_OUTPUT' and node.is_active_output]
    visited = set()
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        if node.bl_idname == 'GeometryNodeIsViewport':
            return True
        if node.type == 'GROUP' and _uses_viewport_output(node.node_tree, checked):
            return True
        pending.extend(link.from_node for socket in node.inputs for link in socket.links
                       if socket.enabled and link.is_valid and not link.is_muted)
    return False


def _scene_losses(depsgraph):
    """Settings with measured effects in Cycles that have no exported equivalent."""
    scene = depsgraph.scene
    render = scene.render
    if render.use_multiview:
        yield ('multiview', 'Multiview requires separate camera projections. '
               'Only the active camera will be rendered.')
    cycles = getattr(scene, 'cycles', None)
    if render.film_transparent and getattr(cycles, 'film_transparent_glass', False):
        yield ('film_transparent_glass', 'Transparent glass compositing is not '
               'supported. Glass will retain coverage.')


class SceneConverter:
    '''
    Converts a blender scene to a Mitsuba-compatible dict.
    Either save it as an XML or load it as a scene.
    '''
    def __init__(self, render=False, *, fail_on_scene_loss=False, use_cycles_surface=None,
                 final_meshes=None, use_cycles_ribbons=None, use_nested_absorption=False,
                 use_pointcloud_spheres=False, use_cycles_rgb_phase_mean=False,
                 reconstruct_rgb_spectra=False, measured_media=None,
                 scene_units_per_meter=None, measured_sources=None, measured_reflectances=None,
                 measured_mesh_emissions=None, use_native_poly_curves=None,
                 skin_shadow_geometry_owners=()):
        """Report known scene differences, optionally refusing them before conversion.

        Source-only callers can select the paired surface shader without
        registering Blender UI settings. None reads the scene's setting,
        defaulting to the generic exporter when the UI is absent.

        use_cycles_ribbons selects static particle strips independently of
        the material model. None keeps the surface-dependent default.

        reconstruct_rgb_spectra marks paired RGB material and light graphs
        for spectral reconstruction in the renderer. It leaves measured
        spectra and the working RGB scene dictionary untouched. For
        MaterialX set this before scene_to_dict. Only the MaterialX reader
        can distinguish Color3 inputs from native spectral expressions.

        final_meshes accepts a mapping of original session IDs to object-space
        triangles, or a callback that validates the graph and returns that mapping.
        See convert.export.final_mesh for the array contract. The caller owns
        freshness of the render data. Geometry is used once, without re-displacing.

        use_pointcloud_spheres enables static ordinary points with explicitly
        assigned smooth diffuse material on the paired CUDA renderer.

        use_native_poly_curves controls packed export of static opaque POLY
        strands with constant radius per strand. None enables this for paired
        CUDA RGB Cycles exports.

        use_nested_absorption enables the experimental static RGB absorbing
        box path for Cycles scenes with box-filtered orthographic sensors.

        use_cycles_rgb_phase_mean enables the Cycles scalar phase preference
        for a homogeneous Rayleigh plus HG scatter material in RGB.

        measured_media maps original Blender Material datablocks to uniform
        coefficient tables with wavelengths_nm, sigma_s, sigma_t and optional g.
        Coefficients are inverse metres. Supply scene_units_per_meter
        for the geometry scale and select volpathmis with spectral MIS enabled.
        Measured media use the existing opt-in spectral export workflow.

        measured_sources maps exact original local light Objects or the World
        to absolute wavelength tables with wavelengths_nm, values and quantity.
        Use radiant_intensity (W/sr/nm) for delta lights, radiance (W/m²/sr/nm)
        for Lambertian Area and uniform World, and irradiance (W/m²/nm) for Sun.
        Supply on-axis intensity for Spot and normal-plane irradiance for Sun.
        Supply scene_units_per_meter and opt into reconstruct_rgb_spectra.
        The working RGB scene remains the preview. Missing, hidden or
        instanced measured placements are rejected.

        measured_mesh_emissions maps exact original local Materials with
        direct constant Emission or static constant opaque Principled BSDF
        without sheen or coat to per-side spectral radiance in W/m²/sr/nm.
        Supply quantity='radiance', wavelengths_nm, values and a positive
        reference_strength. The spectral shape is fixed and radiance scales
        linearly with Blender Strength relative to this setting. The RGB
        preview color is already represented by the supplied spectrum.
        Each nonempty exported material slot owns one area emitter.
        Only direct Emission accepts reference_temperature_K. Its Color must
        come directly from a static Blackbody matching that float32 setting.
        This field checks the preview only. It never supplies a spectrum.

        For additive RGB emitters, replace values with primaries mapping r,
        g and b to per-side spectra at unit drive and reference_strength.
        The additive channels use the scene's linear Rec.709 RGB basis.
        Link the same unmodified straight sRGB RGBA8 PNG to Emission Color
        and Alpha on an unlayered Principled BSDF using the mesh render UVs.
        The RGB graph supplies channel drive, Strength and alpha coverage.
        For a display behind a constant Mix Shader, also select its Emission
        socket using mix_input. Use one opaque sRGB image on render UVs,
        optionally multiplied by bounded static ColorRamp masks. These
        primaries describe additive RGB drive before the shader mix.
        For a Mix Shader with static Layer Weight Facing, set mix_input to
        the Emission socket (1 or 2) and supply the unmasked emitter's
        values at reference_strength. The other socket must be nonemissive.

        measured_reflectances maps exact original local Materials to
        wavelengths_nm and dimensionless reflectance values in [0, 1].
        Assign a direct constant Lambertian Diffuse BSDF in Blender. For
        a two-material map, use {"mix": (first_table, second_table)} with
        a direct Mix Shader, two Lambertian inputs in socket order, and
        an 8-bit RGBA Image Texture Alpha mask using the mesh's render UVs.
        The calibrated spectrum is used only in the opt-in spectral output.
        """
        self.reconstruct_rgb_spectra = reconstruct_rgb_spectra
        self.measured_media = measured_media
        self.measured_sources = measured_sources
        self.measured_reflectances = measured_reflectances
        self.measured_mesh_emissions = measured_mesh_emissions
        self.scene_units_per_meter = scene_units_per_meter
        self.use_nested_absorption = use_nested_absorption
        self.use_cycles_rgb_phase_mean = use_cycles_rgb_phase_mean
        self.use_pointcloud_spheres = use_pointcloud_spheres
        self.use_native_poly_curves = use_native_poly_curves
        self.use_cycles_surface = use_cycles_surface
        self.final_meshes = final_meshes
        self.export_ctx = export_context.ExportContext()
        self.export_ctx.skin_shadow_geometry_owners = frozenset(skin_shadow_geometry_owners)
        self.use_cycles_ribbons = use_cycles_ribbons
        self.fail_on_scene_loss = fail_on_scene_loss
        self.export_ctx.render = render
        # Blender applies the display transform itself to render results
        self.export_ctx.bake_display_transform = not render
        # Objects Blender would actually RENDER, by COLLECTION visibility.
        # Filled in by scene_to_dict; None means "not computed", which
        # `_skip_instance` treats as "do not filter" so a caller driving the
        # converter piecemeal is not silently emptied.
        self.render_visible_objects = None

    def set_path(self, filename, split_files=False):
        """Set the resource root from a scene filename, as in HSR source exports."""
        import os
        if split_files:
            raise ValueError('Split XML export is not supported.')
        self.export_ctx.directory = os.path.dirname(os.path.abspath(filename))

    def scene_to_dict(self, depsgraph, window_manager=None, use_selection=False,
                      ignore_background=None, *, render_engine=None):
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
            Omit the default gray background. Defaults to False for render
            and direct HSR calls, True for a file export.
        render_engine : bpy.types.RenderEngine, optional
            A running Blender job. Pass only from its render callback. Blender
            places the region itself and supplies the motion frame setter.
        """
        ctx = self.export_ctx
        ctx.begin_conversion(depsgraph, render_engine is not None, self.fail_on_scene_loss)
        ctx.reconstruct_rgb_spectra = self.reconstruct_rgb_spectra
        ctx.materialx_converted = False
        ctx.measured_sources = None
        if self.measured_sources:
            from ...convert.export.measured_sources import MeasuredSources
            ctx.measured_sources = MeasuredSources(
                self.measured_sources, self.scene_units_per_meter, self.reconstruct_rgb_spectra)
        ctx.bindings = Bindings()
        ctx.uses_ambient_occlusion = False
        # A zero-area crop cannot describe any valid film.
        RenderRegion.from_render(depsgraph.scene.render)
        for key, message in _scene_losses(depsgraph):
            ctx.scene_loss(key, message)
        if ignore_background is None:
            ignore_background = not ctx.render
        active_camera = getattr(render_engine, 'camera_override', None) or depsgraph.scene.camera
        camera_name = active_camera.name_full if active_camera else None

        def motion_instances():
            self.render_visible_objects = _render_visible_objects(depsgraph.scene)
            for instance in depsgraph.object_instances:
                obj = instance.object
                if obj.type == 'CAMERA':
                    if ctx.render and (obj.name_full != camera_name or instance.is_instance):
                        continue
                elif obj.type not in {'MESH', 'FONT', 'SURFACE', 'META'}:
                    # The Cycles light kernels use the mid-shutter pose.
                    continue
                elif mesh.GeometryExporter.is_prototype(instance):
                    continue
                if not self._skip_instance(instance, use_selection, log=False):
                    yield instance

        try:
            with sample_motion(ctx, depsgraph, render_engine, motion_instances):
                self._convert_scene(depsgraph, window_manager, use_selection,
                                    ignore_background, camera_name)
                from ...convert.export.materials import skin
                skin.finish(ctx)
                ctx.finalize_lights()
                if ctx.measured_sources is not None:
                    ctx.measured_sources.apply(ctx.scene_data)
                if ctx.measured_mesh_emissions is not None:
                    ctx.measured_mesh_emissions.apply(ctx.scene_data)
                if ctx.measured_reflectances is not None:
                    ctx.measured_reflectances.apply(ctx.scene_data)
        finally:
            ctx.finalize_packed()
            ctx.material_override = None

    def _convert_scene(self, depsgraph, window_manager, use_selection, ignore_background,
                       camera_name):
        ctx = self.export_ctx
        b_scene = depsgraph.scene
        layer = depsgraph.view_layer
        settings = getattr(b_scene, 'mitsuba', None)
        ctx.use_cycles_surface = (getattr(settings, 'use_cycles_surface', False)
                                  if self.use_cycles_surface is None
                                  else self.use_cycles_surface)
        ctx.use_cycles_ribbons = (ctx.use_cycles_surface if self.use_cycles_ribbons is None
                                  else self.use_cycles_ribbons)
        native_poly_curves = self.use_native_poly_curves
        if native_poly_curves is None and ctx.use_cycles_surface:
            import mitsuba as mi
            native_poly_curves = mi.variant() == 'cuda_ad_rgb' and b_scene.render.engine == 'CYCLES'
        override = layer.material_override
        if override is not None:
            ctx.material_override = override.evaluated_get(depsgraph)
        ctx.measured_mesh_emissions = None
        if self.measured_mesh_emissions:
            from ...convert.export.measured_mesh_emissions import MeasuredMeshEmissions
            ctx.measured_mesh_emissions = MeasuredMeshEmissions(
                self.measured_mesh_emissions, self.scene_units_per_meter, self.reconstruct_rgb_spectra, override,
                source_layer=b_scene.original.view_layers[layer.name])
        ctx.measured_reflectances = None
        if self.measured_reflectances:
            from ...convert.export.measured_reflectances import MeasuredReflectances
            ctx.measured_reflectances = MeasuredReflectances(
                self.measured_reflectances, self.reconstruct_rgb_spectra, override)
        integrator = convert_integrator(ctx, b_scene)
        media.begin(ctx, integrator, b_scene, layer, nested_absorption=self.use_nested_absorption,
                    cycles_rgb_phase_mean=self.use_cycles_rgb_phase_mean,
                    measured_media=self.measured_media,
                    scene_units_per_meter=self.scene_units_per_meter,
                    spectral_output=self.reconstruct_rgb_spectra)
        ctx.measurement_settings = self._measurement_settings()
        ctx.data_add(integrator)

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

        world_override = getattr(layer, 'world_override', None)
        background = world_override or b_scene.world
        constant_world = None
        has_portal = False
        if background is not None:
            evaluated_world = background.evaluated_get(depsgraph)
            media.world(ctx, evaluated_world)
            if layer.use_sky:
                emitter = world.export_world(ctx, evaluated_world,
                                             ignore_background and world_override is None)
                if (ctx.use_cycles_path and ctx.use_cycles_surface and
                        emitter is not None and emitter['type'] == 'constant'):
                    constant_world = emitter
                    # A viewport graph may keep the previous Cycles
                    # setting after an RNA edit. Rendering evaluates it.
                    settings_world = (evaluated_world if depsgraph.mode == 'RENDER'
                                      else evaluated_world.original)
                    sampling = settings_world.cycles.sampling_method
                if ctx.measured_sources is not None:
                    ctx.measured_sources.bind(evaluated_world, emitter)

        from ...convert.export.final_mesh import FinalMeshes
        final = FinalMeshes(self.final_meshes, depsgraph)
        geometry = mesh.GeometryExporter(self.export_ctx, final)

        # First pass: cameras, lights, and a count of how often each mesh
        # data occurs (repeated data becomes a shapegroup with instances)
        progress_counter = 0
        camera_exported = False
        for object_instance in depsgraph.object_instances:
            if window_manager is not None:
                window_manager.progress_update(progress_counter)
            progress_counter += 1

            evaluated_obj = object_instance.object
            object_type = evaluated_obj.type
            if object_type == 'POINTCLOUD':
                if self._visible_pointcloud(depsgraph, object_instance, use_selection):
                    kind = getattr(evaluated_obj.data, 'type', 'POINTS')
                    reason = 'The static sphere exporter is disabled.'
                    if self.use_pointcloud_spheres:
                        try:
                            parent = object_instance.parent if object_instance.is_instance else None
                            with ctx.bindings.object_scope(ctx, object_instance):
                                pointcloud.export_spheres(ctx, object_instance, parent)
                        except pointcloud.UnsupportedPointCloud as exc:
                            reason = str(exc)
                        else:
                            continue
                    ctx.scene_loss('pointcloud_omitted',
                                   f'Point cloud "{evaluated_obj.name_full}" ({kind}) will be omitted. '
                                   f'{reason}')
                continue

            if object_type == 'CURVES':
                if (layer.use_strand and self._visible_geometry(depsgraph, object_instance, use_selection)
                        and self._native_curve_segments(depsgraph, evaluated_obj)):
                    reason = 'Native POLY strand export is disabled.'
                    if native_poly_curves:
                        try:
                            with ctx.bindings.object_scope(ctx, object_instance):
                                native_curves.export_native_poly_curves(ctx, object_instance)
                        except native_curves.UnsupportedNativeCurves as exc:
                            reason = str(exc)
                        else:
                            continue
                    ctx.scene_loss('native_curves_omitted',
                                   f'Native Curves object "{evaluated_obj.name_full}" will be omitted. '
                                   f'{reason}')
                continue

            if self._skip_instance(object_instance, use_selection):
                continue

            if object_type in {'MESH', 'FONT', 'SURFACE', 'META'}:
                placement = object_instance.parent if object_instance.is_instance else evaluated_obj
                placement_can_affect_matte = not object_instance.is_instance or (
                    object_type == 'MESH' and layer.use_solid and len(evaluated_obj.data.polygons))
                if (evaluated_obj.is_holdout or
                        (placement_can_affect_matte and placement_holdout(placement, layer))):
                    ctx.scene_loss('holdout', f'Holdout on "{evaluated_obj.name}" at '
                                   f'placement "{placement.name}" requires a matte in the camera alpha channel.')
                if evaluated_obj.is_shadow_catcher:
                    ctx.scene_loss('shadow_catcher', f'Shadow catcher "{evaluated_obj.name}" '
                                   'cannot be rendered as ordinary geometry.')
                with ctx.bindings.object_scope(ctx, object_instance):
                    if hair.show_surface(ctx, object_instance):
                        geometry.count_instance(object_instance)
            elif object_type == 'CAMERA':
                # When rendering inside blender, export only the active camera
                render = self.export_ctx.render
                if not render or (evaluated_obj.name_full == camera_name
                                  and not object_instance.is_instance):
                    camera.export_camera(ctx, object_instance, b_scene)
                    camera_exported = True
            elif object_type == 'LIGHT':
                emitter = lights.export_light(ctx, object_instance)
                if emitter is not None and emitter['type'] == 'portal':
                    has_portal = True
                if ctx.measured_sources is not None:
                    ctx.measured_sources.bind(evaluated_obj, emitter, object_instance)
            elif object_type == 'VOLUME':
                # Camera endpoints are known in the second pass.
                pass
            elif object_type == 'CURVE':
                # Leave the spline path alone. The render graph yields
                # its realized surfaces as separate MESH components.
                continue
            else:
                self.export_ctx.log("Object: %s of type '%s' is not supported!" % (evaluated_obj.name_full, object_type), 'WARN')

        if constant_world is not None:
            # Cycles 5.3 LightManager::test_enabled_lights skips spatially
            # constant worlds, even with a manual map size, unless there is
            # a portal. Count only lights that survived the export filters.
            if not has_portal:
                # Keep radiance visible. The scene PMF also removes the
                # competing light PDF when a BSDF ray hits the background.
                constant_world['sampling_weight'] = 0.
            elif sampling == 'NONE':
                # Without a map, use portals exclusively where possible.
                ctx.scene_data['portal_weight'] = 1.

        if ctx.render and not camera_exported and (ctx.blender_result or ctx.fail_on_scene_loss):
            raise ValueError(f'Active render camera {camera_name!r} is missing from '
                             f'view layer {layer.name!r}.')

        # Second pass: convert the geometry. Evaluated objects may not be
        # kept alive across iteration steps, so each one is converted while
        # the iterator points at it.
        for object_instance in depsgraph.object_instances:
            if self._skip_instance(object_instance, use_selection, log=False):
                continue
            if object_instance.object.type == 'VOLUME':
                if ctx.use_volumes:
                    media.export_grid(ctx, object_instance)
            elif object_instance.object.type in {'MESH', 'FONT', 'SURFACE', 'META'}:
                with ctx.bindings.object_scope(ctx, object_instance):
                    if layer.use_solid and hair.show_surface(ctx, object_instance):
                        geometry.export_instance(object_instance)
                    if layer.use_strand:
                        hair.export_hair(self.export_ctx, object_instance)
        final.finish()
        media.finish(ctx)

    @staticmethod
    def _native_curve_segments(depsgraph, obj):
        data = obj.data
        original = obj.original
        render_modifiers = ()
        if depsgraph.mode == 'VIEWPORT' and original.type == 'CURVES':
            render_modifiers = [mod for mod in original.modifiers if mod.show_render]
            if not render_modifiers:
                # Viewport-only geometry never contributes to a Cycles render.
                data = original.data
            elif any(not mod.show_viewport for mod in render_modifiers):
                # A render-only modifier can create strands on an empty base.
                return True
        # Every curve has at least one control point. A one-point curve has
        # no segment in the Cycles hair BVH.
        if len(data.points) > len(data.curves):
            return True
        # A Geometry Nodes viewport branch can produce no strands even
        # when the final branch has strands and both switches are enabled.
        checked = set()
        return any(_uses_viewport_output(mod.node_group, checked)
                   for mod in render_modifiers if mod.type == 'NODES')

    def _visible_pointcloud(self, depsgraph, instance, use_selection):
        return bool(len(instance.object.data.points)) and self._visible_geometry(
            depsgraph, instance, use_selection)

    def _visible_geometry(self, depsgraph, instance, use_selection):
        obj = instance.object
        placement = instance.parent if instance.is_instance else obj
        original = placement.original
        layer = depsgraph.view_layer

        if obj.hide_render or placement.hide_render:
            return False
        if use_selection and not original.select_get(view_layer=layer):
            return False

        if depsgraph.mode == 'RENDER':
            if not instance.show_self:
                return False
        else:
            # Viewport graphs still contain placements disabled for render.
            # Objects from a background scene can be absent from scene.objects.
            if (depsgraph.scene.objects.get(original.name) == original
                    and original not in self.render_visible_objects):
                return False
            collection = placement.instance_collection
            if (instance.is_instance and placement.instance_type == 'COLLECTION'
                    and collection is not None and collection.hide_render):
                return False
            if not instance.is_instance and obj.is_instancer and not obj.show_instancer_for_render:
                return False

        indirect_flags = ('visible_diffuse', 'visible_glossy', 'visible_transmission',
                          'visible_shadow', 'visible_volume_scatter', 'visible_raycast')
        if any(getattr(obj, flag, False) and getattr(placement, flag, False)
               for flag in indirect_flags):
            return True
        if not (obj.visible_camera and placement.visible_camera):
            return False
        # Cycles uses the placement's base flags. Holdout preserves camera
        # visibility even for an indirect-only collection.
        return placement.is_holdout or original.holdout_get(view_layer=layer) or not (
            original.indirect_only_get(view_layer=layer))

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

    def _measurement_settings(self):
        """Freeze the scene-level overrides when the dependency graph is converted."""
        if not (self.measured_media or self.measured_sources or self.measured_reflectances
                or self.measured_mesh_emissions):
            return None
        media_tables = {
            owner.session_uid: (tuple(values['wavelengths_nm']), tuple(values['sigma_s']),
                                tuple(values['sigma_t']), values.get('g', 0.))
            for owner, values in (self.measured_media or {}).items()
        }
        source_tables = {
            owner.session_uid: (tuple(values['wavelengths_nm']), tuple(values['values']),
                                values['quantity'])
            for owner, values in (self.measured_sources or {}).items()
        }
        from ...convert.export.measured_reflectances import reflectance_signatures
        reflectance_tables = reflectance_signatures(self.measured_reflectances or {})
        from ...convert.export.measured_mesh_emissions import _signature
        mesh_tables = {owner.session_uid: _signature(owner, data)
                       for owner, data in (self.measured_mesh_emissions or {}).items()}
        return (self.reconstruct_rgb_spectra, self.scene_units_per_meter, media_tables,
                source_tables, reflectance_tables, mesh_tables)

    def _output_data(self):
        if getattr(self.export_ctx, 'measurement_settings', None) != self._measurement_settings():
            raise ValueError('Repeat scene_to_dict after changing measured overrides or the spectral export settings.')
        self.export_ctx.finalize_packed()
        self.export_ctx.finalize_lights()
        data = self.export_ctx.scene_data
        if (getattr(self.export_ctx, 'materialx_converted', False) and
                self.export_ctx.reconstruct_rgb_spectra != self.reconstruct_rgb_spectra):
            raise ValueError('Set reconstruct_rgb_spectra before scene_to_dict for MaterialX '
                             'and convert again after changing it.')
        sources = getattr(self.export_ctx, 'measured_sources', None)
        if sources is not None:
            data = sources.apply(data)
        emissions = getattr(self.export_ctx, 'measured_mesh_emissions', None)
        if emissions is not None:
            data = emissions.apply(data)
        reflectances = getattr(self.export_ctx, 'measured_reflectances', None)
        if reflectances is not None:
            data = reflectances.apply(data)
        if self.reconstruct_rgb_spectra:
            from .spectral import reconstruct_rgb_graphs
            data = reconstruct_rgb_graphs(data)
        from .image_resources import share_image_lookups
        return share_image_lookups(data)

    def dict_to_xml(self, filename):
        import os
        if os.environ.get("MITSUBA_BLENDER_DEBUG"):
            self._check_dict(self.export_ctx.scene_data)
        import mitsuba as mi
        # The shapes reference entries of the shared container, which is
        # only readable once its dictionary is in place
        data = self._output_data()
        config = mi.parser.ParserConfig(mi.variant())
        state = mi.parser.parse_dict(config, data)
        # The scene ships the Python plugins it uses and imports them
        plugin_bundle.bundle_plugins(state, self.export_ctx.directory or os.path.dirname(filename))
        # Reorder the plugins so they are written in a legible order
        mi.parser.transform_reorder(config, state)
        # The exporter already placed the mesh container and the textures
        # in the output directory, matching the relative references in the dict.
        mi.parser.write_file(state, filename, True)

    def scene_dict(self):
        """Return finalized, location-independent resources for mi.load_dict."""
        import os
        # A resources entry resolves the relative file references against
        # the export directory; it must precede the entries that use them
        data = {'type': 'scene',
                'resources': {'type': 'resources',
                              'path': os.path.abspath(self.export_ctx.directory)}}
        data.update(self._output_data())
        return data

    def dict_to_scene(self):
        import mitsuba as mi
        if mi.variant() != 'cuda_ad_spectral':
            if getattr(self.export_ctx, 'measured_media', None):
                raise ValueError('Loading a measured medium requires the cuda_ad_spectral variant.')
            if getattr(self.export_ctx, 'measured_sources', None):
                raise ValueError('Loading measured sources requires the cuda_ad_spectral variant.')
            if getattr(self.export_ctx, 'measured_mesh_emissions', None):
                raise ValueError('Loading measured mesh emission requires the cuda_ad_spectral variant.')
            if getattr(self.export_ctx, 'measured_reflectances', None):
                raise ValueError('Loading measured reflectances requires the cuda_ad_spectral variant.')
        return mi.load_dict(self.scene_dict())

    @contextmanager
    def bound_scene(self):
        """Load a scene and release ambient occlusion back-references on exit."""
        scene = self.dict_to_scene()
        if not getattr(self.export_ctx, 'uses_ambient_occlusion', False):
            yield scene
            return
        from mitsuba.python.plugins.textures import ambient_occlusion
        with ambient_occlusion.bound_scene(scene):
            yield scene
