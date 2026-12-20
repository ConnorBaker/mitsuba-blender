"""Visible collection children and original vertex or face prototypes."""

from types import SimpleNamespace

import bpy
import pytest


@pytest.mark.parametrize('mode, packed, instances', [
    ('COLLECTION', 2, 0),
    ('VERTS', 1, 4),
    ('FACES', 2, 0),
])
def test_parented_mesh(hsr_cuda_scene, tmp_path, mode, packed, instances):
    exporter, scene = hsr_cuda_scene
    bpy.data.objects.remove(bpy.data.objects['Light'])
    child = bpy.data.objects['Cube']
    if mode == 'COLLECTION':
        sources = bpy.data.collections.new('Sources')
        source = child.copy()
        source.data = child.data.copy()
        source.location.x = 5.
        sources.objects.link(source)
        parent = bpy.data.objects.new('Rack', None)
        scene.collection.objects.link(parent)
        parent.instance_type = mode
        parent.instance_collection = sources
    else:
        bpy.ops.mesh.primitive_plane_add(size=10)
        parent = bpy.context.active_object
        parent.instance_type = mode
    child.parent = parent
    bpy.context.view_layer.update()

    converter = exporter.SceneConverter(render=True, use_cycles_surface=True,
                                         fail_on_scene_loss=True)
    converter.set_path(str(tmp_path / 'scene.xml'))
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    types = [item.get('type') for item in converter.export_ctx.scene_data.values()
             if isinstance(item, dict)]
    # The collection generates a separate source mesh. Vertex and face
    # instancing instead place the child on each element of the plane.
    assert types.count('packed') == packed
    assert types.count('instance') == instances
    assert types.count('shapegroup') == int(instances > 0)


def test_evaluated_parent(hsr_cuda_scene):
    exporter, _ = hsr_cuda_scene
    # An animated instancing mode can differ on the final render graph.
    parent = SimpleNamespace(instance_type='NONE',
                             original=SimpleNamespace(instance_type='VERTS'))
    item = SimpleNamespace(is_instance=False, object=SimpleNamespace(parent=parent))
    assert not exporter.mesh.GeometryExporter.is_prototype(item)
    parent.instance_type = 'VERTS'
    assert exporter.mesh.GeometryExporter.is_prototype(item)
