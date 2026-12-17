"""Instancing export tests: shared data becomes shapegroup + instances."""

import sys

import bpy
import pytest


@pytest.fixture
def exporter(mi_addon):
    """Returns a function that exports the current scene to a Mitsuba scene."""
    import mitsuba as mi

    def _export(directory, render=True):
        mi.set_variant('scalar_rgb')
        bpy.context.scene.render.engine = 'MITSUBA'
        converter = sys.modules[mi_addon].io.exporter.SceneConverter(render=render)
        converter.export_ctx.directory = str(directory)
        # The filmic stage of exported films needs a JIT variant, and these
        # tests inspect meshes in scalar_rgb
        converter.export_ctx.bake_display_transform = False
        depsgraph = bpy.context.evaluated_depsgraph_get()
        converter.scene_to_dict(depsgraph)
        return converter

    return _export


def count_types(converter, type_name):
    return sum(1 for v in converter.export_ctx.scene_data.values()
               if isinstance(v, dict) and v.get('type') == type_name)


def remove_default_light():
    # Point lights export as sphere emitter shapes, which would skew the
    # shape counts these tests assert on
    bpy.data.objects.remove(bpy.data.objects['Light'])


def test_linked_duplicates_share_a_shapegroup(fresh_scene, exporter, tmp_path):
    remove_default_light()
    b_cube = bpy.data.objects['Cube']
    duplicate = bpy.data.objects.new('Cube2', b_cube.data)
    duplicate.location = (4.0, 0.0, 0.0)
    bpy.context.collection.objects.link(duplicate)

    converter = exporter(tmp_path, render=False)
    assert count_types(converter, 'shapegroup') == 1
    assert count_types(converter, 'instance') == 2
    group = next(v for v in converter.export_ctx.scene_data.values()
                 if isinstance(v, dict) and v.get('type') == 'shapegroup')
    parts = [v for v in group.values()
             if isinstance(v, dict) and v.get('type') == 'packed']
    assert len(parts) == 1

    scene = converter.dict_to_scene()
    assert len(scene.shapes()) == 2


def test_material_override_prevents_instancing(fresh_scene, exporter, tmp_path):
    b_cube = bpy.data.objects['Cube']
    duplicate = bpy.data.objects.new('Cube2', b_cube.data)
    duplicate.location = (4.0, 0.0, 0.0)
    bpy.context.collection.objects.link(duplicate)
    override = bpy.data.materials.new('Override')
    duplicate.material_slots[0].link = 'OBJECT'
    duplicate.material_slots[0].material = override

    converter = exporter(tmp_path, render=False)
    assert count_types(converter, 'shapegroup') == 0
    assert count_types(converter, 'instance') == 0
    plys = [v for v in converter.export_ctx.scene_data.values()
            if isinstance(v, dict) and v.get('type') == 'packed']
    assert sorted(p['bsdf']['id'] for p in plys) \
        == ['mat-Material', 'mat-Override']


def test_collection_instances(fresh_scene, exporter, tmp_path):
    remove_default_light()
    proto = bpy.data.collections.new('Proto')
    b_cube = bpy.data.objects['Cube']
    bpy.context.collection.objects.unlink(b_cube)
    proto.objects.link(b_cube)

    for i in range(3):
        empty = bpy.data.objects.new(f'Instancer{i}', None)
        empty.instance_type = 'COLLECTION'
        empty.instance_collection = proto
        empty.location = (4.0 * i, 0.0, 0.0)
        bpy.context.collection.objects.link(empty)

    converter = exporter(tmp_path, render=True)
    assert count_types(converter, 'shapegroup') == 1
    assert count_types(converter, 'instance') == 3

    scene = converter.dict_to_scene()
    assert len(scene.shapes()) == 3
    # The instance transforms are distinct
    centers = set()
    for shape in scene.shapes():
        bbox = shape.bbox()
        centers.add(round(0.5 * (bbox.min.x + bbox.max.x), 3))
    assert len(centers) == 3


def test_vertex_instancer_prototype_is_hidden(fresh_scene, exporter, tmp_path):
    b_cube = bpy.data.objects['Cube']
    bpy.ops.mesh.primitive_plane_add(size=10)
    plane = bpy.context.active_object
    b_cube.parent = plane
    plane.instance_type = 'VERTS'

    converter = exporter(tmp_path, render=False)
    # One instance per plane vertex; none at the prototype's own location
    assert count_types(converter, 'shapegroup') == 1
    assert count_types(converter, 'instance') == 4
    # The plane itself is still a plain top-level shape
    assert count_types(converter, 'packed') == 1


def test_particle_instances(fresh_scene, exporter, tmp_path):
    remove_default_light()
    emitter = bpy.data.objects['Cube']
    psys = emitter.modifiers.new('ps', 'PARTICLE_SYSTEM').particle_system
    settings = psys.settings
    settings.count = 5
    settings.render_type = 'OBJECT'
    settings.frame_start = settings.frame_end = 1
    settings.physics_type = 'NO'
    bpy.ops.mesh.primitive_ico_sphere_add(location=(20.0, 0.0, 0.0))
    settings.instance_object = bpy.context.active_object
    bpy.context.view_layer.update()

    converter = exporter(tmp_path, render=False)
    assert count_types(converter, 'shapegroup') == 1
    # 5 particles plus the prototype object itself
    assert count_types(converter, 'instance') == 6

    scene = converter.dict_to_scene()
    assert len(scene.shapes()) == 7


def test_shared_emissive_mesh_avoids_shapegroup(fresh_scene, exporter,
                                                tmp_path):
    # Mitsuba rejects emitters inside a shapegroup, so linked duplicates
    # with an emissive material fall back to per-occurrence plain shapes
    remove_default_light()
    b_mat = bpy.data.materials.new('Emitter')
    b_mat.use_nodes = True
    tree = b_mat.node_tree
    tree.nodes.remove(tree.nodes['Principled BSDF'])
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Strength'].default_value = 5.0
    tree.links.new(emission.outputs['Emission'],
                   tree.nodes['Material Output'].inputs['Surface'])
    b_cube = bpy.data.objects['Cube']
    b_cube.data.materials.clear()
    b_cube.data.materials.append(b_mat)
    duplicate = bpy.data.objects.new('Cube2', b_cube.data)
    duplicate.location = (4.0, 0.0, 0.0)
    bpy.context.collection.objects.link(duplicate)

    converter = exporter(tmp_path, render=True)
    assert count_types(converter, 'shapegroup') == 0
    assert count_types(converter, 'instance') == 0
    assert any('emissive' in w for w in converter.export_ctx.warnings)

    scene = converter.dict_to_scene()
    assert len(scene.shapes()) == 2
    assert all(s.emitter() is not None for s in scene.shapes())
    # Each occurrence keeps its own transform
    centers = {round(0.5 * (s.bbox().min.x + s.bbox().max.x), 3)
               for s in scene.shapes()}
    assert len(centers) == 2


@pytest.mark.parametrize('object_type', ['FONT', 'META', 'SURFACE'])
@pytest.mark.parametrize('keep', ['both', 'original', 'MESH'])
def test_converted_mesh_component_once(fresh_scene, exporter, mi_addon,
                                       monkeypatch, tmp_path, object_type, keep):
    # Some graphs contain only the original object. Simulate either record
    # being filtered out before the geometry counting pass.
    remove_default_light()
    bpy.data.objects.remove(bpy.data.objects['Cube'], do_unlink=True)
    if object_type == 'SURFACE':
        bpy.ops.surface.primitive_nurbs_surface_surface_add()
        original = bpy.context.object
    else:
        if object_type == 'FONT':
            data = bpy.data.curves.new('Caption', type='FONT')
            data.body = 'AB'
        else:
            data = bpy.data.metaballs.new('Blob')
            data.elements.new()
        original = bpy.data.objects.new(data.name, data)
        bpy.context.collection.objects.link(original)
    if keep != 'both':
        wanted_type = object_type if keep == 'original' else keep
        converter = sys.modules[mi_addon].io.exporter.SceneConverter
        skip = converter._skip_instance

        def filtered(self, instance, *args, **kwargs):
            obj = instance.object
            if obj.original == original and obj.type != wanted_type:
                return True
            return skip(self, instance, *args, **kwargs)

        monkeypatch.setattr(converter, '_skip_instance', filtered)

    result = exporter(tmp_path)
    assert count_types(result, 'packed') == 1
    assert count_types(result, 'instance') == 0
    assert result.export_ctx.packed_count == 1


@pytest.mark.parametrize('object_type', ['FONT', 'SURFACE'])
def test_converted_collection_preserves_coincident_placements(fresh_scene, exporter,
                                                              tmp_path, object_type):
    remove_default_light()
    bpy.data.objects.remove(bpy.data.objects['Cube'], do_unlink=True)
    proto = bpy.data.collections.new('Converted prototype')
    if object_type == 'SURFACE':
        bpy.ops.surface.primitive_nurbs_surface_surface_add()
        original = bpy.context.object
        for collection in tuple(original.users_collection):
            collection.objects.unlink(original)
    else:
        curve = bpy.data.curves.new('Caption', type='FONT')
        curve.body = 'AB'
        original = bpy.data.objects.new('Caption', curve)
    proto.objects.link(original)
    for i in range(3):
        empty = bpy.data.objects.new('Placement', None)
        empty.instance_type = 'COLLECTION'
        empty.instance_collection = proto
        empty.location.x = 4 if i == 2 else 0
        bpy.context.collection.objects.link(empty)

    result = exporter(tmp_path)
    assert count_types(result, 'shapegroup') == 1
    assert result.export_ctx.packed_count == 1
    offsets = sorted(float(item['to_world'].translation()[0])
                     for item in result.export_ctx.scene_data.values()
                     if isinstance(item, dict) and item.get('type') == 'instance')
    assert offsets == [0, 0, 4]
