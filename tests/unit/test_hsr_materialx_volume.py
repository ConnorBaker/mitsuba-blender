"""Use the factory-loaded Blender scene to check MaterialX interiors."""

import bpy
import numpy as np
import pytest

from test_hsr_media import fog, _export, _one
from test_hsr_render_features import _f12


def _solid(fog, tmp_path, *, units=100., subsurface=False):
    import MaterialX as mx

    _, _, compat, cube = fog
    material = bpy.data.materials.new('Absorbing glass')
    compat.ensure_node_tree(material)
    cube.data.materials.append(material)
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Glass', 'surfaceshader')
    doc.addMaterialNode('Block', shader)
    if subsurface:
        shader.setInputValue('subsurface_weight', 1.)
        shader.setInputValue('subsurface_radius', 4.)
        shader.setInputValue('subsurface_radius_scale', mx.Color3(.25, .5, 1.))
        shader.setInputValue('subsurface_color', mx.Color3(0., 0., 0.))
    else:
        shader.setInputValue('transmission_weight', 1.)
        shader.setInputValue('transmission_depth', 2.)
        shader.setInputValue('transmission_color', mx.Color3(.25, .5, .8), 'color3')
    shader.setInputValue('specular_ior', 1.)
    shader.setInputValue('specular_roughness', 0.)
    path = tmp_path / 'solid.mtlx'
    mx.writeToXmlFile(doc, str(path))
    settings = material.mitsuba
    settings.materialx_file = str(path)
    settings.materialx_units_per_meter = units
    return material


@pytest.mark.parametrize('inside', [False, True])
def test_materialx_slab(fog, tmp_path, inside):
    import drjit as dr
    import mitsuba as mi

    _, scene, _, _ = fog
    _solid(fog, tmp_path)
    if inside:
        scene.camera.location.z = 0.
    scene.camera.data.mitsuba.samplers.independent.sample_count = 64
    converter = _export(fog, tmp_path)
    assert mi.variant() == 'cuda_ad_rgb' and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    assert _one(converter, 'open_pbr_surface')['transmission_color'] == 1.
    assert _one(converter, 'homogeneous')['albedo'] == 0.
    assert ('medium' in _one(converter, 'orthographic')) == inside
    assert 'interior' in _one(converter, 'packed')
    distance = 1. - scene.camera.data.clip_start if inside else 2.
    target = np.power([.25, .5, .8], distance / 2.)
    image = np.asarray(mi.render(converter.dict_to_scene(), spp=64, seed=641))
    np.testing.assert_allclose(image[..., :3].mean((0, 1)), target, atol=.022)
    if not inside:
        image = _f12(scene, tmp_path / 'slab.exr')
        np.testing.assert_allclose(image[..., :3].mean((0, 1)), target, atol=.022)


def test_materialx_activates_volume_integrator(fog, tmp_path):
    _solid(fog, tmp_path)
    converter = _export(fog, tmp_path, cycles=True)
    assert _one(converter, 'volpath')['cycles_lobe_limits']
    assert 'interior' in _one(converter, 'packed')


def test_subsurface_finite_slab(fog, tmp_path):
    """Black observed color gives a pure absorber at a matched boundary."""
    import mitsuba as mi

    exporter, scene, _, _ = fog
    material = _solid(fog, tmp_path, subsurface=True)
    with pytest.raises(exporter.export_context.ExportLoss, match='subsurface_model'):
        _export(fog, tmp_path / 'no-opt-in')
    material.mitsuba.use_openpbr_subsurface = True
    converter = _export(fog, tmp_path / 'subsurface')
    assert _one(converter, 'open_pbr_surface')['transmission_color'] == 1.
    assert _one(converter, 'homogeneous')['albedo'] == 0.
    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    direct = np.asarray(mi.render(converter.dict_to_scene(), spp=64, seed=414))
    # Two scene units of travel, mean free paths [1, 2, 4].
    np.testing.assert_allclose(direct[..., :3].mean((0, 1)), np.exp([-2., -1., -.5]), atol=.022)
    bpy.context.view_layer.use_volumes = False
    with pytest.raises(exporter.export_context.ExportLoss, match='materialx_volume_disabled'):
        _export(fog, tmp_path / 'no-volumes')


@pytest.mark.parametrize('case,reason', [
    ('missing_units', 'scene_units_per_meter'), ('open', 'closed'),
    ('overlap', 'overlap'), ('two_media', 'conflicts with the Blender Volume'),
    ('world', 'MaterialX interior and world volume'),
])
def test_materialx_boundary_requirements(fog, tmp_path, case, reason):
    import bmesh

    _, scene, compat, cube = fog
    material = _solid(fog, tmp_path, units=0. if case == 'missing_units' else 100.)
    if case == 'two_media':
        tree = material.node_tree
        absorption = tree.nodes.new('ShaderNodeVolumeAbsorption')
        tree.links.new(absorption.outputs[0], tree.nodes['Material Output'].inputs['Volume'])
    elif case == 'world':
        tree = compat.ensure_node_tree(scene.world)
        scatter = tree.nodes.new('ShaderNodeVolumeScatter')
        scatter.inputs['Density'].default_value = .125
        tree.links.new(scatter.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    elif case == 'overlap':
        other = cube.copy()
        scene.collection.objects.link(other)
        other.location.x += .5
    elif case == 'open':
        mesh = bmesh.new()
        mesh.from_mesh(cube.data)
        mesh.faces.ensure_lookup_table()
        mesh.faces.remove(mesh.faces[0])
        mesh.to_mesh(cube.data)
        mesh.free()
    with pytest.raises(Exception, match=reason):
        _export(fog, tmp_path, cycles=True)
