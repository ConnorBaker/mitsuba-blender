"""Exercise the paired export from Blender through actual packed boundaries without rendering."""

from pathlib import Path
import sys

import bmesh
import bpy
import mitsuba as mi
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mitsuba_blender.compat import ensure_node_tree
from mitsuba_blender.convert import ConversionError
from mitsuba_blender.io.exporter import SceneConverter


def _medium(owner, coefficient):
    tree = ensure_node_tree(owner)
    tree.nodes.clear()
    terms = tree.nodes.new('ShaderNodeVolumeCoefficients')
    terms.inputs['Absorption Coefficients'].default_value = coefficient
    terms.inputs['Scatter Coefficients'].default_value = (0., 0., 0.)
    terms.inputs['Emission Coefficients'].default_value = (0., 0., 0.)
    output_type = 'ShaderNodeOutputWorld' if isinstance(owner, bpy.types.World) else 'ShaderNodeOutputMaterial'
    output = tree.nodes.new(output_type)
    tree.links.new(terms.outputs[0], output.inputs['Volume'])
    return terms


@pytest.fixture
def boxes(fresh_scene):
    if bpy.app.version < (5, 3, 0):
        pytest.skip('The fixture uses the Blender 5.3 Cycles coefficient closure.')
    previous_variant = mi.variant()
    mi.set_variant('scalar_rgb')
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.cycles.pixel_filter_type = 'BOX'
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    bpy.data.objects.remove(bpy.data.objects['Cube'], do_unlink=True)
    bpy.data.objects.remove(bpy.data.objects['Light'], do_unlink=True)
    camera = scene.camera
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 1.
    camera.data.clip_start = .125
    camera.data.dof.use_dof = False
    camera.rotation_euler = (0., 0., 0.)
    camera.location = (0., 0., 4.)
    mat = bpy.data.materials.new('Shared absorption')
    terms = _medium(mat, (.4, .3, .2))
    _medium(scene.world, (.05, .02, .1))
    objects = {}
    # Export child-first regardless of the containment order.
    for name, scale in [('Inner', (.7, .7, 1.)), ('Outer', (3., 3., 3.))]:
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.object
        obj.name = name
        obj.scale = scale
        obj.data.materials.append(mat)
        objects[name] = obj
    try:
        yield scene, objects, terms
    finally:
        if previous_variant is not None:
            mi.set_variant(previous_variant)


def _export(path, *, opt_in=True):
    converter = SceneConverter(render=True, fail_on_scene_loss=True, use_nested_absorption=opt_in)
    converter.export_ctx.export_ids = True
    converter.set_path(str(path / 'scene.xml'))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter


def _sigma(node):
    sigma_t = node['sigma_t']
    return node['scale'] * np.asarray(sigma_t['value'] if isinstance(sigma_t, dict) else sigma_t)


@pytest.mark.parametrize('z, scale, start', [(4., 2.4, 'world'), (1.5, 2.4, 'parent'), (0., 1., 'child')])
def test_nested_absorption_interfaces(boxes, tmp_path, z, scale, start):
    scene, _, _ = boxes
    scene.camera.location.z = z
    scene.camera.data.ortho_scale = scale
    converter = _export(tmp_path)
    nodes = converter.scene_dict()
    inner = nodes['mesh-Inner']
    outer = nodes['mesh-Outer']
    assert inner['index'] < outer['index']
    sensor = next(e for e in nodes.values() if isinstance(e, dict) and e.get('type') == 'orthographic')
    assert outer['interior'] == inner['exterior']
    refs = dict(world=outer['exterior'], parent=outer['interior'], child=inner['interior'])
    assert sensor['medium'] == refs[start]
    for name, coeff in [('world', (.05, .02, .1)), ('parent', (.45, .32, .3)), ('child', (.85, .62, .5))]:
        np.testing.assert_allclose(_sigma(nodes[refs[name]['id']]), coeff, rtol=1e-6, atol=0.)
    loaded = converter.dict_to_scene()
    assert loaded.sensors()[0].get_medium().id() == refs[start]['id']

    # Same ray first crosses Inner if it starts inside Outer, then exits
    # Inner back into Outer. The side choice comes from Mitsuba's shape
    # intersection using the packed triangles, not the scene dictionary.
    ray = mi.Ray3f([0., 0., 1.375], [0., 0., -1.])
    first = loaded.ray_intersect(ray)
    assert first.is_valid() and first.shape.id() == 'mesh-Inner'
    assert first.target_medium(ray.d).id() == refs['child']['id']
    second = loaded.ray_intersect(first.spawn_ray(ray.d))
    assert second.is_valid() and second.shape.id() == 'mesh-Inner'
    assert second.target_medium(ray.d).id() == refs['parent']['id']


@pytest.mark.parametrize('opt_in', [False, True])
def test_disjoint_absorption_in_vacuum(boxes, tmp_path, opt_in):
    scene, objects, _ = boxes
    scene.world = None
    objects['Inner'].location.x = 6.
    nodes = _export(tmp_path, opt_in=opt_in).scene_dict()
    inner = nodes['mesh-Inner']
    outer = nodes['mesh-Outer']
    sensor = nodes['Camera']
    assert all('exterior' not in node for node in (inner, outer))
    assert 'medium' not in sensor
    for node in (inner, outer):
        np.testing.assert_allclose(_sigma(nodes[node['interior']['id']]), (.4, .3, .2), rtol=1e-6)


def test_nested_absorption_in_vacuum(boxes, tmp_path):
    scene, _, _ = boxes
    scene.world = None
    scene.camera.location.z = 0.
    nodes = _export(tmp_path).scene_dict()
    inner = nodes['mesh-Inner']
    outer = nodes['mesh-Outer']
    assert 'exterior' not in outer
    assert inner['exterior'] == outer['interior']
    assert nodes['Camera']['medium'] == inner['interior']
    np.testing.assert_allclose(_sigma(nodes[inner['interior']['id']]), (.8, .6, .4), rtol=1e-6)


@pytest.mark.parametrize('failure, reason', (
    ('default', 'possible overlap'),
    ('straddling_near', 'near plane may cross'),
    ('partial_overlap', 'strictly nested or separated'),
    ('tangent', 'strictly nested or separated'),
    ('rotation', 'positive axis-aligned'),
    ('scatter', 'cannot combine scattering'),
    ('emission', 'cannot combine scattering or emitting'),
    ('shape', 'box'),
    ('inverted_face', 'must face outward'),
    ('surface', 'requires volume-only'),
    ('perspective', 'requires a static orthographic'),
    ('wide_filter', 'requires a box camera filter'),
    ('mixed_material', 'one fully visible volume-only part'),
))
def test_nested_absorption_refusals(boxes, tmp_path, failure, reason):
    scene, objects, terms = boxes
    inner = objects['Inner']
    if failure == 'straddling_near':
        scene.camera.location.z = 0.
        scene.camera.data.ortho_scale = 2.4
    elif failure == 'partial_overlap':
        inner.location.x = 2.8
    elif failure == 'tangent':
        inner.location.z = 2.
    elif failure == 'rotation':
        inner.rotation_euler.z = .2
    elif failure == 'scatter':
        terms.inputs['Scatter Coefficients'].default_value = (.1, 0., 0.)
    elif failure == 'emission':
        terms.inputs['Emission Coefficients'].default_value = (.1, 0., 0.)
    elif failure == 'shape':
        inner.data.vertices[0].co.x = 0.
    elif failure == 'inverted_face':
        mesh = bmesh.new()
        try:
            mesh.from_mesh(inner.data)
            bmesh.ops.reverse_faces(mesh, faces=[next(iter(mesh.faces))])
            mesh.to_mesh(inner.data)
            inner.data.update()
        finally:
            mesh.free()
    elif failure == 'surface':
        tree = terms.id_data
        surface = tree.nodes.new('ShaderNodeBsdfDiffuse')
        tree.links.new(surface.outputs[0], tree.get_output_node('CYCLES').inputs['Surface'])
    elif failure == 'perspective':
        scene.camera.data.type = 'PERSP'
    elif failure == 'wide_filter':
        scene.cycles.pixel_filter_type = 'GAUSSIAN'
    elif failure == 'mixed_material':
        inner.data.materials.append(bpy.data.materials.new('Non volume'))
        inner.data.polygons[0].material_index = 1
    with pytest.raises(ConversionError, match=reason):
        _export(tmp_path, opt_in=failure != 'default')
