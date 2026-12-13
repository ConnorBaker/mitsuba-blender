"""Packed Blender geometry with a slotted face and a conflicting quad diagonal."""

import bpy
import numpy as np
import pytest
from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _ceiling(scene, distinct):
    material, shader = _surface(scene)
    # The first face has an opening between x = 1 and 3. The second
    # has a reflex vertex at (6, .5), so the 0--2 diagonal is outside.
    xy = [(0, 0), (4, 0), (4, 2), (3, 2), (3, .5), (1, .5), (1, 2), (0, 2),
          (5, 0), (6, .5), (8, 0), (5, 3),
          (9, 0), (10, 0), (9, 1)]
    mesh = bpy.data.meshes.new('SlottedCeiling')
    mesh.from_pydata([(x, y, 0.) for x, y in xy], [],
                     [tuple(range(8)), (8, 9, 10, 11), (12, 13, 14)])
    cube = bpy.data.objects['Cube']
    cube.data = mesh
    mesh.materials.append(material)
    second = material.copy()
    if distinct:
        # The parser can combine equivalent BSDFs before merging meshes.
        second.node_tree.nodes[shader.name].inputs['Base Color'].default_value = (.7, .2, .1, 1.)
    mesh.materials.append(second)
    mesh.polygons[1].material_index = 1
    mesh.update()
    # Confirm Blender itself flipped the conflicting quad and retained
    # both triangle-to-polygon and corner maps.
    mesh.calc_loop_triangles()
    tris = [t for t in mesh.loop_triangles if t.polygon_index == 1]
    assert len(tris) == 2
    assert set(tris[0].loops) & set(tris[1].loops) == {9, 11}


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('render', [False, True])
@pytest.mark.parametrize('use_default', [True, False])
@pytest.mark.parametrize('distinct', [True, False])
def test_preserve_cutouts(hsr_cuda_scene, tmp_path, paired, render, use_default, distinct):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _ceiling(scene, distinct)
    assert scene.mitsuba.blender_triangulation
    props = bpy.ops.export_scene.mitsuba.get_rna_type().properties
    assert props['blender_triangulation'].default
    converter = exporter.SceneConverter(render=render, fail_on_scene_loss=True,
                                        use_cycles_surface=paired)
    ctx = converter.export_ctx
    assert ctx.blender_triangulation
    if not use_default:
        ctx.blender_triangulation = False
    ctx.bake_display_transform = False
    _export(exporter, tmp_path, converter=converter)
    assert ctx.blender_triangulation == use_default
    assert ctx.use_cycles_surface == paired
    with converter.bound_scene() as loaded:
        meshes = [shape for shape in loaded.shapes() if isinstance(shape, mi.Mesh)]
        meshes.sort(key=lambda m: m.face_count())
        merged = len(meshes) == 1 and not distinct
        assert [m.face_count() for m in meshes] == ([9] if merged else [2, 7])
        # Fan splits add two copies of each exterior triangle. The small
        # standalone triangle shares its material with the slotted face.
        areas = [np.asarray(m.surface_area()).item() for m in meshes]
        expected = [3.75, 5.5] if use_default else [5.25, 10.]
        np.testing.assert_allclose(areas, [sum(expected)] if merged else expected, atol=2e-6)

        def hit(x, y):
            ray = mi.Ray3f(mi.Point3f(x, y, 1.), mi.Vector3f(0., 0., -1.))
            return bool(dr.all(loaded.ray_test(ray)))

        assert hit(1.8, .3) and hit(5.4, 1.2) and hit(9.1, .2)
        assert hit(2.2, 1.2) != use_default
        assert hit(6.1, .2) != use_default
