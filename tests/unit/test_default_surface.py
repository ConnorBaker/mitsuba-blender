"""Compare mesh defaults with Blender's authored Principled shader."""

import bpy
import pytest


@pytest.mark.parametrize('empty_slot', [False, True])
def test_cycles_default_surface(hsr_cuda_scene, tmp_path, empty_slot):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    cube = bpy.data.objects['Cube']
    cube.data.materials.clear()
    if empty_slot:
        cube.data.materials.append(None)

    other = cube.copy()
    other.data = cube.data.copy()
    other.location.x = 4.
    scene.collection.objects.link(other)
    other.data.materials.clear()
    material = bpy.data.materials.new('AuthoredDefault')
    if material.node_tree is None:
        material.use_nodes = True
    other.data.materials.append(material)
    tree = material.node_tree
    shader = tree.nodes.new('ShaderNodeBsdfPrincipled')
    tree.links.new(shader.outputs[0], tree.nodes['Material Output'].inputs['Surface'])

    converter = exporter.SceneConverter(render=True, use_cycles_surface=True,
                                         fail_on_scene_loss=True)
    converter.set_path(str(tmp_path / 'scene.xml'))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    ctx = converter.export_ctx
    ids = {item['bsdf']['id'] for item in ctx.scene_data.values()
           if isinstance(item, dict) and item.get('type') == 'packed'}
    assert ids == {'default-bsdf', 'mat-AuthoredDefault'}
    default = ctx.data_get('default-bsdf')
    assert default['type'] == 'blender_principled'
    assert default['multiscatter'] and default['two_sided']

    # Test both sides and include grazing incidence where replacing the
    # dielectric lobe with grey diffuse noticeably changes the BSDF.
    reference = mi.load_dict(ctx.data_get('mat-AuthoredDefault'))
    candidate = mi.load_dict(default)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = dr.normalize(mi.Vector3f([0., 1., 1.], 0., [1., .2, -.2]))
    wo = mi.Vector3f(-si.wi.x, 0., si.wi.z)
    bsdf_ctx = mi.BSDFContext()
    value, pdf = reference.eval_pdf(bsdf_ctx, si, wo)
    result, density = candidate.eval_pdf(bsdf_ctx, si, wo)
    assert dr.all(pdf > 0.)
    dr.assert_allclose(result, value, rtol=2.e-5, atol=1.e-6)
    dr.assert_allclose(density, pdf, rtol=2.e-5, atol=1.e-6)
