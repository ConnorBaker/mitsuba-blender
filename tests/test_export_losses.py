"""Contract tests for the features this exporter DROPPED, and for the values it got wrong.

No render, no reference image -- the exported dict and the loss keys are the artifacts.

Two kinds of assertion live here, and they are the two halves of the same standard ("full
compatibility, and an error when something is unsupported -- never a silent fallback"):

  * A WRONG VALUE has a right answer, so it is asserted directly. The world's RGB node used to
    export `Node.color`, which is the node's colour in the SHADER EDITOR -- not what it
    outputs. An empty material slot used to `continue`, which deleted the faces assigned to
    it, where Cycles renders them with its default surface.

  * AN UNSUPPORTED FEATURE has no right answer, so what is asserted is that it is REPORTED --
    a keyed WARN, which `ExportContext.log` turns into `ExportLoss` unless the caller named
    that key in MITSUBA_BLENDER_ALLOW_LOSS.

Every "it warns" test is paired with a control asserting SILENCE when the feature is not in
use. That pairing is the point rather than decoration: a check that fires on every scene gets
whitelisted, and a whitelisted key swallows the case that mattered. Blender's own 4.1 splash
scene is the worked example -- it carries `is_shadow_catcher` on 23 LIGHT objects, where
Cycles ignores it entirely, so an ungated object-visibility check would fire 23 times on a
scene that exports exactly.
"""

import contextlib
import importlib
import os
import tempfile

import mitsuba as mi
# Same reason as `test_scene_dict_contract.py`: the exporter builds `mi.ScalarTransform4f` and
# Mitsuba exposes no type before a variant is chosen. Nothing here renders.
mi.set_variant("scalar_rgb")

import bpy
import pytest


class _NullProgress:
    def progress_update(self, value):
        pass


def _module(name):
    # The addon package is literally named `mitsuba-blender`, so it is not importable with the
    # `import` statement and every test in this directory reaches it this way.
    return importlib.import_module(name)


@contextlib.contextmanager
def _losses_recorded():
    """Record every loss instead of raising, so one export can report all of them.

    The RAISING half is asserted separately, in `test01_*`; here the keys themselves are the
    measurement, and a test that stopped at the first one could not tell "warns once" from
    "warns about everything".
    """
    previous = os.environ.get('MITSUBA_BLENDER_ALLOW_LOSS')
    os.environ['MITSUBA_BLENDER_ALLOW_LOSS'] = 'all'
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('MITSUBA_BLENDER_ALLOW_LOSS', None)
        else:
            os.environ['MITSUBA_BLENDER_ALLOW_LOSS'] = previous


def _empty_scene():
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x, scene.render.resolution_y = 64, 32
    return scene


# The exporter WRITES -- one PLY per mesh part, plus any texture it has to save -- relative to
# `export_ctx.directory`, which defaults to the empty string, i.e. the working directory. Left
# alone, running these tests litters the repository root with a `meshes/` tree.
_SCRATCH = tempfile.mkdtemp(prefix='mitsuba-blender-tests-')


def _export(directory=None):
    """Export the current scene; return (scene dict, {loss key: count})."""
    exporter = _module("mitsuba-blender.io.exporter")
    converter = exporter.SceneConverter()
    converter.export_ctx.directory = str(directory if directory is not None else _SCRATCH)
    with _losses_recorded():
        converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), _NullProgress())
    return converter.export_ctx.scene_data, dict(converter.export_ctx.accepted_losses)


def _plugins(scene_data, kind):
    return [v for v in scene_data.values() if isinstance(v, dict) and v.get('type') == kind]


def _the(scene_data, kind):
    found = _plugins(scene_data, kind)
    assert len(found) == 1, f"expected exactly one '{kind}', got {len(found)}"
    return found[0]


def _grid(name):
    """A 2x2-face grid, so that faces can be split across two material slots."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
    obj = bpy.context.object
    obj.name = name
    return obj


def _node_material(name):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    return material


def _camera(scene):
    bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0), rotation=(1.5707963, 0.0, 0.0))
    camera = bpy.context.object
    camera.data.lens = 50.0
    scene.camera = camera
    return camera


# ============================ the loss guard itself ====================================

def test01_an_unaccepted_loss_raises_rather_than_logging():
    """The mechanism the rest of this file leans on: a keyed WARN is fatal by default.

    Asserted on the hair-particle path because that is the one Blender's own 4.1 splash scene
    walks -- two 10,000-strand PATH systems, both render-enabled, which used to fall off the
    end of the OBJECT/COLLECTION if/elif with no `else` and simply not be exported.
    """
    export_context = _module("mitsuba-blender.io.exporter.export_context")
    exporter = _module("mitsuba-blender.io.exporter")

    _empty_scene()
    obj = _grid('Hairy')
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.particle_system_add()
    obj.particle_systems[0].settings.type = 'HAIR'
    obj.particle_systems[0].settings.render_type = 'PATH'

    previous = os.environ.pop('MITSUBA_BLENDER_ALLOW_LOSS', None)
    try:
        converter = exporter.SceneConverter()
        with pytest.raises(export_context.ExportLoss) as excinfo:
            converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), _NullProgress())
    finally:
        if previous is not None:
            os.environ['MITSUBA_BLENDER_ALLOW_LOSS'] = previous
    assert 'particles_dropped' in str(excinfo.value)


def test02_particle_systems_that_ARE_expressible_say_nothing():
    """VACUITY CONTROL for test01 -- and for the two ways a system is inert in Cycles too."""
    _empty_scene()
    obj = _grid('Hairy')
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.particle_system_add()
    settings = obj.particle_systems[0].settings
    settings.type = 'HAIR'

    settings.render_type = 'NONE'
    assert 'particles_dropped' not in _export()[1], "'NONE' draws nothing in Cycles either"

    settings.render_type = 'PATH'
    obj.modifiers[0].show_render = False
    assert 'particles_dropped' not in _export()[1], "a render-disabled system is not a loss"


# ============================ wrong values =============================================

def test03_a_world_RGB_node_exports_what_it_OUTPUTS():
    """`Node.color` is the node's header colour in the shader editor, not its value.

    The two are independent, and the old code read the wrong one -- so a world driven by an
    RGB node was lit by whatever tint the node had been given in the UI.
    """
    scene = _empty_scene()
    world = bpy.data.worlds.new('W')
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    background = next(n for n in tree.nodes if n.type == 'BACKGROUND')
    rgb = tree.nodes.new('ShaderNodeRGB')
    rgb.outputs['Color'].default_value = (0.1, 0.2, 0.3, 1.0)
    rgb.color = (0.9, 0.8, 0.7)
    assert tuple(rgb.color) != tuple(rgb.outputs['Color'].default_value)[:3], \
        "this test is vacuous unless the two differ"
    tree.links.new(rgb.outputs['Color'], background.inputs['Color'])
    background.inputs['Strength'].default_value = 2.0

    radiance = _the(_export()[0], 'constant')['radiance']['value']
    assert [round(c, 6) for c in radiance] == [0.2, 0.4, 0.6]


def test04_the_world_output_is_the_ACTIVE_one_not_the_one_named_in_english():
    """A duplicate output is 'World Output.001', and the name lookup found the WRONG node.

    Silent in the worst way: with two outputs where the active one is the duplicate, the
    exporter used to export the graph Blender does not render, with no warning at all. The
    MATERIAL path in the same file was already hardened for exactly this.
    """
    scene = _empty_scene()
    world = bpy.data.worlds.new('W')
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    inactive_output = next(n for n in tree.nodes if n.bl_idname == 'ShaderNodeOutputWorld')
    next(n for n in tree.nodes if n.type == 'BACKGROUND') \
        .inputs['Color'].default_value = (1.0, 0.0, 0.0, 1.0)

    active_output = tree.nodes.new('ShaderNodeOutputWorld')
    blue = tree.nodes.new('ShaderNodeBackground')
    blue.inputs['Color'].default_value = (0.0, 0.0, 1.0, 1.0)
    tree.links.new(blue.outputs['Background'], active_output.inputs['Surface'])
    active_output.is_active_output = True

    assert inactive_output.name == 'World Output' and not inactive_output.is_active_output, \
        "the premise is that the ENGLISH-NAMED node is the inactive one"
    radiance = _the(_export()[0], 'constant')['radiance']['value']
    assert [round(c, 4) for c in radiance] == [0.0, 0.0, 1.0]


def test05_an_empty_material_slot_keeps_its_faces():
    """Cycles renders a null material with its default surface; this used to delete it.

    `if not mat: continue` skipped the whole mesh part, so every face assigned to an empty
    slot was silently absent from the exported scene.
    """
    _empty_scene()
    obj = _grid('EmptySlot')
    obj.data.materials.append(_node_material('Real'))
    obj.data.materials.append(None)
    for index, polygon in enumerate(obj.data.polygons):
        polygon.material_index = index % 2
    assert any(p.material_index == 1 for p in obj.data.polygons)

    scene_data, losses = _export()
    shapes = _plugins(scene_data, 'ply')
    assert len(shapes) == 2, "the empty slot's faces are a mesh part, not a hole"
    assert sorted(s['bsdf']['id'] for s in shapes) == ['default-bsdf', 'mat-Real']
    assert scene_data['default-bsdf']['type'] == 'twosided'
    # Reported, because `default-bsdf` is a stand-in rather than Cycles' default surface.
    assert losses.get('empty_material_slot') == 1


def test06_an_empty_slot_with_no_faces_is_not_a_loss():
    """VACUITY CONTROL for test05: a slot nothing is assigned to changes no pixel."""
    _empty_scene()
    obj = _grid('EmptySlotNoFaces')
    obj.data.materials.append(_node_material('Real'))
    obj.data.materials.append(None)
    for polygon in obj.data.polygons:
        polygon.material_index = 0

    scene_data, losses = _export()
    assert 'empty_material_slot' not in losses
    assert len(_plugins(scene_data, 'ply')) == 1


def test07_an_OBJECT_linked_material_slot_is_honoured():
    """Two objects, one mesh, different materials -- which is what the object link is FOR.

    The exporter read `b_mesh.materials[...]`, the DATA side only, so both objects exported
    with the mesh's material and the second object's own material never appeared.
    """
    scene = _empty_scene()
    data_object = _grid('ShareA')
    data_object.data.materials.append(_node_material('DataMat'))

    object_linked = bpy.data.objects.new('ShareB', data_object.data)
    scene.collection.objects.link(object_linked)
    object_linked.location = (5.0, 0.0, 0.0)
    object_linked.material_slots[0].link = 'OBJECT'
    object_linked.material_slots[0].material = _node_material('ObjMat')
    assert object_linked.data.materials[0].name == 'DataMat', \
        "the premise is that the DATA side still says something else"

    scene_data, _ = _export()
    assert 'mat-DataMat' in scene_data and 'mat-ObjMat' in scene_data
    assert sorted(s['bsdf']['id'] for s in _plugins(scene_data, 'ply')) \
        == ['mat-DataMat', 'mat-ObjMat']


def test08_a_non_node_material_is_two_sided():
    """Every other diffuse in the exporter goes through `two_sided_bsdf`; this one did not.

    A bare Mitsuba `diffuse` returns black for a ray hitting the back of the surface, so a
    non-node material on any open mesh went black from behind.

    Driven through `b_material_to_dict` with a stub rather than a datablock because Blender
    5.2 deprecates `Material.use_nodes` and ignores an attempt to clear it -- the branch is
    still reachable from older .blend files, which is why the fix stays.
    """
    materials = _module("mitsuba-blender.io.exporter.materials")
    exporter = _module("mitsuba-blender.io.exporter")

    class _NonNodeMaterial:
        name = 'Flat'
        use_nodes = False
        diffuse_color = (0.25, 0.5, 0.75, 1.0)

    converted = materials.b_material_to_dict(
        exporter.SceneConverter().export_ctx, _NonNodeMaterial())
    assert converted['type'] == 'twosided'
    assert converted['bsdf']['type'] == 'diffuse'
    assert [round(c, 4) for c in converted['bsdf']['reflectance']['value']] == [0.25, 0.5, 0.75]


# ============================ microfacet distributions =================================

def test09_ashikhmin_shirley_raises_rather_than_becoming_beckmann():
    """It was in `RoughnessMode` mapped to 'beckmann' -- a different NDF, substituted silently.

    Only ONE entry in that table is a deliberate downgrade ('MULTI_GGX', tracked separately
    because fixing it needs a plugin change); this one was undocumented.
    """
    materials = _module("mitsuba-blender.io.exporter.materials")

    class _Glossy:
        bl_idname = 'ShaderNodeBsdfAnisotropic'
        name = 'Glossy'
        distribution = 'ASHIKHMIN_SHIRLEY'

    assert 'ASHIKHMIN_SHIRLEY' not in materials.RoughnessMode
    with pytest.raises(NotImplementedError) as excinfo:
        materials.microfacet_distribution(_Glossy())
    assert 'ASHIKHMIN_SHIRLEY' in str(excinfo.value)

    _Glossy.distribution = 'GGX'
    assert materials.microfacet_distribution(_Glossy()) == 'ggx'
    assert materials.RoughnessMode.get('MULTI_GGX') == 'ggx', "left alone on purpose"


def _refraction_material(name, distribution):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    for node in list(tree.nodes):
        if node.type == 'BSDF_PRINCIPLED':
            tree.nodes.remove(node)
    output = next(n for n in tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial')
    refraction = tree.nodes.new('ShaderNodeBsdfRefraction')
    refraction.distribution = distribution
    tree.links.new(refraction.outputs['BSDF'], output.inputs['Surface'])
    return material


@pytest.mark.parametrize('distribution, warns', [('BECKMANN', False), ('GGX', True)])
def test10_the_refraction_nodes_distribution_is_read(distribution, warns):
    """It was never read at all, where Glossy and Glass both read theirs.

    It cannot be forwarded either: the `refraction` plugin hard-codes `MicrofacetType.Beckmann`
    and declares no `distribution` property, so GGX is reported rather than passed on.
    """
    _empty_scene()
    obj = _grid('Refr')
    obj.data.materials.append(_refraction_material('Refr', distribution))

    scene_data, losses = _export()
    assert 'dummy_material' not in losses, "the material must still convert"
    assert len(_plugins(scene_data, 'refraction')) == 1
    assert (losses.get('refraction_distribution', 0) > 0) is warns


# ============================ colour attributes ========================================

def test11_a_vertex_colour_node_with_no_layer_name_resolves_to_the_mesh():
    """`layer_name` defaults to '', which produced the attribute name `vertex_`.

    No mesh carries that, so the lookup either failed inside the renderer or evaluated to
    nothing. In Blender it means "the mesh's active colour attribute".
    """
    _empty_scene()
    obj = _grid('VCol')
    obj.data.color_attributes.new(name='MyCol', type='BYTE_COLOR', domain='CORNER')
    material = _node_material('VColMat')
    tree = material.node_tree
    vertex_colour = tree.nodes.new('ShaderNodeVertexColor')
    assert vertex_colour.layer_name == '', "the premise is the empty default"
    tree.links.new(vertex_colour.outputs['Color'],
                   tree.nodes['Principled BSDF'].inputs['Base Color'])
    obj.data.materials.append(material)

    base_colour = _the(_export()[0], 'blender_principled')['base_color']
    assert base_colour == {'type': 'mesh_attribute', 'name': 'vertex_MyCol'}


def test12_reading_a_vertex_colour_nodes_ALPHA_is_refused():
    """The identical defect commit 41c0f71 fixed for Image Texture, one node over.

    `from_socket` was ignored, so an Alpha read returned the Colour. Here it cannot be
    answered at all: `src/shapes/blender.cpp` transports a colour layer as three floats per
    vertex, so the alpha never leaves Blender. Refusal surfaces as `dummy_material`, the same
    way every other unconvertible graph in this exporter does.
    """
    _empty_scene()
    obj = _grid('VColAlpha')
    obj.data.color_attributes.new(name='MyCol', type='BYTE_COLOR', domain='CORNER')
    material = _node_material('VColAlphaMat')
    tree = material.node_tree
    vertex_colour = tree.nodes.new('ShaderNodeVertexColor')
    tree.links.new(vertex_colour.outputs['Alpha'],
                   tree.nodes['Principled BSDF'].inputs['Metallic'])
    obj.data.materials.append(material)

    assert _export()[1].get('dummy_material') == 1


def test13_a_vertex_colour_layer_the_mesh_does_not_have_is_refused():
    """Otherwise it fails inside the renderer, long after the export would have to be redone."""
    _empty_scene()
    obj = _grid('VColMissing')
    obj.data.color_attributes.new(name='Present', type='BYTE_COLOR', domain='CORNER')
    material = _node_material('VColMissingMat')
    tree = material.node_tree
    vertex_colour = tree.nodes.new('ShaderNodeVertexColor')
    vertex_colour.layer_name = 'Absent'
    tree.links.new(vertex_colour.outputs['Color'],
                   tree.nodes['Principled BSDF'].inputs['Base Color'])
    obj.data.materials.append(material)

    assert _export()[1].get('dummy_material') == 1


# ============================ displacement =============================================

def test14_a_linked_displacement_socket_is_reported():
    """Only `Surface` was ever followed; the word 'Displacement' occurred nowhere under io/.

    Seven of Blender's 4.1 splash scene's node materials link it, including the walls.
    """
    _empty_scene()
    obj = _grid('Disp')
    material = _node_material('DispMat')
    tree = material.node_tree
    output = next(n for n in tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial')
    displacement = tree.nodes.new('ShaderNodeDisplacement')
    tree.links.new(displacement.outputs['Displacement'], output.inputs['Displacement'])
    material.displacement_method = 'BUMP'
    obj.data.materials.append(material)

    assert _export()[1].get('displacement_dropped') == 1

    tree.links.remove(output.inputs['Displacement'].links[0])
    assert 'displacement_dropped' not in _export()[1], \
        "an unlinked socket is not a loss"


# ============================ the camera ===============================================

def test15_depth_of_field_becomes_a_thinlens_sensor():
    """`dof` was two TODOs and no code, so every camera exported as a pinhole.

    Mitsuba's `thinlens` is `perspective` plus a circular aperture, so this is expressible:
    Cycles derives the aperture RADIUS from the f-number as `(lens * 1e-3) / (2 * fstop)`, and
    `aperture_radius` is a radius in scene units.
    """
    scene = _empty_scene()
    camera = _camera(scene)

    assert 'aperture_radius' not in _the(_export()[0], 'perspective')

    camera.data.dof.use_dof = True
    camera.data.dof.aperture_fstop = 2.0
    camera.data.dof.focus_distance = 7.0
    scene_data, losses = _export()
    sensor = _the(scene_data, 'thinlens')
    assert sensor['aperture_radius'] == pytest.approx(50e-3 / (2.0 * 2.0))
    assert sensor['focus_distance'] == pytest.approx(7.0)
    assert 'fov' in sensor and 'near_clip' in sensor and 'far_clip' in sensor
    # `thinlens` has no principal point offset, so it must not be handed one.
    assert 'principal_point_offset_x' not in sensor
    assert not losses, "a plain circular aperture is fully expressible"


def test16_a_focus_OBJECT_overrides_the_focus_distance_field():
    """With a focus object Blender ignores the number in the UI; reading it focuses nowhere.

    Both `thinlens` and Blender measure the focal plane along the camera's view axis, so the
    object's origin is projected onto it.
    """
    scene = _empty_scene()
    camera = _camera(scene)          # at (0, -4, 0), looking down +Y
    camera.data.dof.use_dof = True
    camera.data.dof.focus_distance = 999.0
    target = bpy.data.objects.new('Focus', None)
    scene.collection.objects.link(target)
    target.location = (3.0, 2.0, 0.0)   # 6.0 along the view axis, 3.0 off to the side

    # The control: with no focus object the UI number IS the answer.
    assert _the(_export()[0], 'thinlens')['focus_distance'] == pytest.approx(999.0)

    camera.data.dof.focus_object = target
    assert _the(_export()[0], 'thinlens')['focus_distance'] == pytest.approx(6.0, abs=1e-5)


@pytest.mark.parametrize('setup, key', [
    (lambda cam: setattr(cam.data.dof, 'aperture_blades', 6), 'camera_dof_bokeh'),
    (lambda cam: setattr(cam.data, 'shift_x', 0.1), 'camera_dof_shift'),
    (lambda cam: setattr(cam.data, 'type', 'ORTHO'), 'camera_dof_ortho'),
])
def test17_the_parts_of_depth_of_field_mitsuba_cannot_express_are_reported(setup, key):
    """A polygonal/anamorphic aperture, a lens shift, and an orthographic camera.

    None is expressible: `thinlens` samples a disc, has no principal point offset, and
    `orthographic` has no aperture at all.
    """
    scene = _empty_scene()
    camera = _camera(scene)
    camera.data.dof.use_dof = True
    assert not _export()[1], "the control: none of these fire before the setup below"
    setup(camera)
    assert _export()[1].get(key) == 1


def test18_the_sensor_fit_axis_follows_the_PIXEL_aspect_ratio():
    """Blender compares `res_x * pixel_aspect_x` against `res_y * pixel_aspect_y`.

    Comparing the bare resolutions picked the other axis on any non-square-pixel render and
    exported a different field of view. The aspect itself has no `hdrfilm` counterpart, so it
    is reported as well.
    """
    scene = _empty_scene()
    _camera(scene)
    scene.render.resolution_x = scene.render.resolution_y = 100

    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = 1.0, 1.0
    scene_data, losses = _export()
    assert 'pixel_aspect' not in losses
    assert _the(scene_data, 'perspective')['fov_axis'] == 'x'

    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = 1.0, 2.0
    scene_data, losses = _export()
    assert _the(scene_data, 'perspective')['fov_axis'] == 'y'
    assert losses.get('pixel_aspect') == 1


# ============================ scene- and layer-wide switches ===========================

@pytest.mark.parametrize('setup, key', [
    (lambda scene: setattr(scene.render, 'use_motion_blur', True), 'motion_blur_dropped'),
    (lambda scene: setattr(scene.render, 'use_border', True), 'render_border'),
    (lambda scene: setattr(scene.render, 'film_transparent', True), 'film_transparent'),
    (lambda scene: setattr(bpy.context.view_layer, 'material_override',
                           _node_material('Override')), 'material_override_dropped'),
])
def test19_scene_switches_nothing_reads_are_reported(setup, key):
    scene = _empty_scene()
    _grid('Plain')
    assert not _export()[1], "the control: a plain scene is loss-free"
    setup(scene)
    assert _export()[1].get(key) == 1


@pytest.mark.parametrize('flag', ['holdout', 'indirect_only'])
def test20_layer_collection_holdout_and_indirect_only_are_reported(flag):
    """These live on the LAYER COLLECTION -- Blender 5.2 has no `Object.indirect_only`."""
    scene = _empty_scene()
    _grid('Plain')
    collection = bpy.data.collections.new('Sub')
    scene.collection.children.link(collection)
    layer_collection = bpy.context.view_layer.layer_collection.children['Sub']

    assert 'layer_collection_visibility_dropped' not in _export()[1]
    setattr(layer_collection, flag, True)
    assert _export()[1].get('layer_collection_visibility_dropped') == 1


def test21_holdout_and_shadow_catcher_are_reported_on_GEOMETRY_only():
    """The gate is the test. Every Blender object has these properties; Cycles acts on
    geometry, and Blender's own 4.1 splash scene sets `is_shadow_catcher` on 23 LIGHT objects
    where it does nothing -- so an ungated check fires 23 times on a scene that exports
    exactly, and the key gets whitelisted.
    """
    scene = _empty_scene()
    mesh_object = _grid('Catcher')
    mesh_object.is_shadow_catcher = True

    lamp = bpy.data.objects.new('Lamp', bpy.data.lights.new('L', 'AREA'))
    scene.collection.objects.link(lamp)
    lamp.is_shadow_catcher = True
    lamp.is_holdout = True

    assert _export()[1].get('object_visibility_dropped') == 1

    mesh_object.is_shadow_catcher = False
    assert 'object_visibility_dropped' not in _export()[1], \
        "the lamp's flags are inert in Cycles and must not be reported"


def test22_world_ray_visibility_is_reported():
    """Mitsuba's environment emitters have no per-ray-type visibility, unlike a Shape.

    Hiding an HDRI from the camera is the standard way to light a scene without seeing the
    map, and it changes every pixel not covered by geometry.
    """
    scene = _empty_scene()
    world = bpy.data.worlds.new('W')
    scene.world = world
    world.use_nodes = True
    next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND') \
        .inputs['Color'].default_value = (0.4, 0.4, 0.4, 1.0)

    assert 'world_visibility_dropped' not in _export()[1]
    world.cycles_visibility.camera = False
    assert _export()[1].get('world_visibility_dropped') == 1


@pytest.mark.parametrize('attribute, value, key', [
    ('projection', 'MIRROR_BALL', 'envmap_projection'),
    ('interpolation', 'Closest', 'envmap_interpolation'),
])
def test23_environment_texture_projection_and_interpolation_are_read(
        tmp_path, attribute, value, key):
    """`envmap` is equirectangular and bilinear, and neither setting was read.

    A MIRROR_BALL world -- an image of a chrome sphere -- was reinterpreted as a
    latitude-longitude map and rendered as an unrecognisable smear of the same file.
    """
    scene = _empty_scene()
    world = bpy.data.worlds.new('W')
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    background = next(n for n in tree.nodes if n.type == 'BACKGROUND')
    environment = tree.nodes.new('ShaderNodeTexEnvironment')

    image = bpy.data.images.new('Env', 8, 4, float_buffer=True)
    image.pixels[:] = [0.3, 0.4, 0.5, 1.0] * (8 * 4)
    image.file_format = 'OPEN_EXR'
    image.filepath_raw = str(tmp_path / 'env.exr')
    image.save()
    environment.image = image
    tree.links.new(environment.outputs['Color'], background.inputs['Color'])

    # `ShaderNodeTexEnvironment` has no `extension` property, unlike `ShaderNodeTexImage`.
    assert not hasattr(environment, 'extension')

    assert not (set(_export(tmp_path)[1]) & {'envmap_projection', 'envmap_interpolation'})
    setattr(environment, attribute, value)
    assert _export(tmp_path)[1].get(key) == 1
