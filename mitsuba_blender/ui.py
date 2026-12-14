import bpy


class MitsubaPanel:
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    COMPAT_ENGINES = {'MITSUBA'}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES


class MITSUBA_RENDER_PT_integrator(MitsubaPanel, bpy.types.Panel):
    bl_idname = 'MITSUBA_RENDER_PT_integrator'
    bl_label = 'Integrator'
    bl_context = 'render'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.mitsuba
        layout.prop(settings, 'active_integrator', text='Integrator')
        getattr(settings.available_integrators, settings.active_integrator).draw(layout)
        layout.prop(settings, 'custom_integrator')
        scene = context.scene
        if hasattr(scene, 'cycles') and not settings.custom_integrator.strip():
            layout.prop(settings, 'use_cycles_path')
            if settings.use_cycles_path:
                box = layout.box()
                for prop in ('max_bounces', 'diffuse_bounces', 'glossy_bounces',
                             'transmission_bounces', 'transparent_max_bounces',
                             'blur_glossy', 'sample_clamp_direct', 'sample_clamp_indirect'):
                    box.prop(scene.cycles, prop)


class MITSUBA_RENDER_PT_film(MitsubaPanel, bpy.types.Panel):
    bl_idname = 'MITSUBA_RENDER_PT_film'
    bl_label = 'Film and Motion Blur'
    bl_context = 'render'

    def draw(self, context):
        scene = context.scene
        layout = self.layout
        layout.prop(scene.render, 'film_transparent')
        layout.prop(scene.render, 'use_motion_blur')
        if scene.render.use_motion_blur:
            box = layout.box()
            box.prop(scene.render, 'motion_blur_position')
            box.prop(scene.render, 'motion_blur_shutter')
            box.template_curve_mapping(scene.render, 'motion_blur_shutter_curve')
            if hasattr(scene, 'cycles'):
                box.prop(scene.cycles, 'rolling_shutter_type')
                if scene.cycles.rolling_shutter_type != 'NONE':
                    box.prop(scene.cycles, 'rolling_shutter_duration')
            box.prop(context.view_layer, 'use_motion_blur', text='Blur This View Layer')
        layout.prop(context.view_layer, 'material_override')
        if hasattr(context.view_layer, 'world_override'):
            layout.prop(context.view_layer, 'world_override')


class MITSUBA_MATERIAL_PT_materialx(MitsubaPanel, bpy.types.Panel):
    bl_idname = 'MITSUBA_MATERIAL_PT_materialx'
    bl_label = 'MaterialX Surface'
    bl_context = 'material'

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.material is not None

    def draw(self, context):
        layout = self.layout
        settings = context.material.mitsuba
        layout.prop(settings, 'materialx_file')
        if settings.materialx_file:
            layout.label(text='Replaces the Blender surface in Mitsuba', icon='INFO')
            layout.prop(settings, 'materialx_material')
            layout.prop(settings, 'materialx_geometry')
            if settings.materialx_geometry or settings.materialx_look:
                layout.prop(settings, 'materialx_look')
                if settings.materialx_geometry and settings.materialx_material:
                    layout.label(text='Choose a material name or a geometry path', icon='ERROR')
                elif not settings.materialx_geometry:
                    layout.label(text='A look requires a geometry path', icon='ERROR')
            layout.prop(settings, 'translate_standard_surface')
            layout.prop(settings, 'use_materialx_opaque_film')
            layout.prop(settings, 'use_openpbr_coat')
            layout.prop(settings, 'use_cycles_layers')
            if settings.use_openpbr_coat and settings.use_cycles_layers:
                layout.label(text='Select only one coating model', icon='ERROR')
            layout.prop(settings, 'luminance_scale')
            layout.prop(settings, 'materialx_units_per_meter')
            layout.prop(settings, 'use_openpbr_subsurface')
            if settings.use_openpbr_subsurface and not settings.materialx_units_per_meter:
                layout.label(text='Specify scene units for subsurface travel', icon='ERROR')


class MITSUBA_CAMERA_PT_sampler(MitsubaPanel, bpy.types.Panel):
    bl_idname = 'MITSUBA_CAMERA_PT_sampler'
    bl_label = 'Sampler'
    bl_context = 'render'

    def draw(self, context):
        layout = self.layout
        camera = context.scene.camera
        if camera is None:
            layout.label(text='No active camera')
            return
        settings = camera.data.mitsuba
        layout.prop(settings, 'active_sampler', text='Sampler')
        getattr(settings.samplers, settings.active_sampler).draw(layout)


class MITSUBA_CAMERA_PT_rfilter(MitsubaPanel, bpy.types.Panel):
    bl_idname = 'MITSUBA_CAMERA_PT_rfilter'
    bl_label = 'Reconstruction Filter'
    bl_context = 'render'

    def draw(self, context):
        layout = self.layout
        camera = context.scene.camera
        if camera is None:
            layout.label(text='No active camera')
            return
        settings = camera.data.mitsuba
        layout.prop(settings, 'active_rfilter', text='Filter')
        getattr(settings.rfilters, settings.active_rfilter).draw(layout)


def draw_device(self, context):
    if context.engine != 'MITSUBA':
        return
    layout = self.layout
    layout.use_property_split = True
    layout.use_property_decorate = False
    layout.column().prop(context.scene.mitsuba, 'variant')
    layout.column().prop(context.scene.mitsuba, 'export_mode')
    layout.column().prop(context.scene.mitsuba, 'blender_triangulation')
    layout.column().prop(context.scene.mitsuba, 'use_cycles_surface')


def get_compatible_panels():
    '''Built-in panels that should also show up for the Mitsuba engine.'''
    exclude_panels = {
        'VIEWLAYER_PT_filter',
        'VIEWLAYER_PT_layer_passes',
        'RENDER_PT_simplify',
        'RENDER_PT_color_management',
        'RENDER_PT_freestyle',
        'RENDER_PT_gpencil',
    }
    return [panel for panel in bpy.types.Panel.__subclasses__()
            if 'BLENDER_RENDER' in getattr(panel, 'COMPAT_ENGINES', ())
            and panel.__name__ not in exclude_panels]


classes = (
    MITSUBA_RENDER_PT_integrator,
    MITSUBA_RENDER_PT_film,
    MITSUBA_MATERIAL_PT_materialx,
    MITSUBA_CAMERA_PT_sampler,
    MITSUBA_CAMERA_PT_rfilter,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.RENDER_PT_context.append(draw_device)
    for panel in get_compatible_panels():
        panel.COMPAT_ENGINES.add('MITSUBA')


def unregister():
    for panel in get_compatible_panels():
        panel.COMPAT_ENGINES.discard('MITSUBA')
    bpy.types.RENDER_PT_context.remove(draw_device)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
