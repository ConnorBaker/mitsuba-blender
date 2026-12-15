"""Recreate Blender inputs from paired dictionaries without changing the scene engine."""

import importlib
from types import SimpleNamespace

import pytest


def _import(mi_addon, props, children=()):
    messages = []
    converter = importlib.import_module(f'{mi_addon}.convert.importer.materials')
    state = SimpleNamespace(nodes=[SimpleNamespace(props=p) for p in children])
    context = SimpleNamespace(mi_state=state, log=lambda msg, level: messages.append(msg))
    mat = converter.convert_material(context, props)
    assert not messages, messages
    output = mat.node_tree.get_output_node('CYCLES')
    return mat, output.inputs['Surface'].links[0].from_node


def test_principled_parameters(hsr_cuda_scene, mi_addon):
    import mitsuba as mi
    props = mi.Properties('blender_principled')
    props['spec_tint'] = mi.ScalarColor3f(.2, .3, .8)
    props['spec_ior_level'] = .4
    props['eta'] = 1.2
    props['alpha'] = .55
    props['diffuse_roughness'] = .73
    props['clearcoat_roughness'] = .21
    props['clearcoat_normalmap'] = mi.ScalarColor3f(.75, .5, 1.)
    props['normalmap'] = mi.ScalarColor3f(.5, .25, 1.)
    props['multiscatter'] = False
    props['bump_map_correction'] = False
    mat, shader = _import(mi_addon, props)
    assert shader.bl_idname == 'ShaderNodeBsdfPrincipled'
    assert shader.distribution == 'GGX'
    assert not mat.cycles.use_bump_map_correction
    for name, value in [('IOR', 1.2), ('Alpha', .55), ('Specular IOR Level', .4),
                        ('Coat Roughness', .21), ('Diffuse Roughness', .73)]:
        assert shader.inputs[name].default_value == pytest.approx(value)
    assert shader.inputs['Specular Tint'].default_value[:3] == pytest.approx([.2, .3, .8])
    for name, expected in [('Normal', [.5, .25, 1.]), ('Coat Normal', [.75, .5, 1.])]:
        normal = shader.inputs[name].links[0].from_node
        assert normal.inputs['Color'].default_value[:3] == pytest.approx(expected)


@pytest.mark.parametrize('kind,name', [('glass', 'ShaderNodeBsdfGlass'),
                                        ('glossy', 'ShaderNodeBsdfAnisotropic')])
def test_signed_axes(hsr_cuda_scene, mi_addon, kind, name):
    import mitsuba as mi
    props = mi.Properties('blender_' + kind)
    props['roughness'] = .35
    props['anisotropy'] = -.7
    props['rotation'] = .17
    props['distribution'] = 'multi_ggx'
    props['color'] = mi.ScalarColor3f(.13, .25, .79)
    if kind == 'glass':
        props['ior'] = 1.37
    _, shader = _import(mi_addon, props)
    assert shader.bl_idname == name and shader.distribution == 'MULTI_GGX'
    assert shader.inputs['Color'].default_value[:3] == pytest.approx([.13, .25, .79])
    assert shader.inputs['Roughness'].default_value == pytest.approx(.35)
    assert shader.inputs['Anisotropy'].default_value == pytest.approx(-.7)
    assert shader.inputs['Rotation'].default_value == pytest.approx(.17)
    if kind == 'glass':
        assert shader.inputs['IOR'].default_value == pytest.approx(1.37)


def test_conductor_unbounded(hsr_cuda_scene, mi_addon):
    import mitsuba as mi
    props = mi.Properties('blender_metallic')
    props['fresnel'] = 'conductor'
    props['ior'] = mi.ScalarColor3f(.2, 1.35, 2.4)
    props['extinction'] = mi.Properties.ResolvedReference(0)
    field = mi.Properties('srgb')
    field['color'] = mi.ScalarColor3f(3., 2.7, 1.4)
    field['unbounded'] = True
    _, shader = _import(mi_addon, props, [field])
    assert shader.fresnel_type == 'PHYSICAL_CONDUCTOR'
    assert shader.inputs['IOR'].default_value[:] == pytest.approx([.2, 1.35, 2.4])
    assert shader.inputs['Extinction'].default_value[:] == pytest.approx([3., 2.7, 1.4])


def test_thin_glass_is_principled(hsr_cuda_scene, mi_addon):
    import mitsuba as mi
    props = mi.Properties('blender_thin_glass')
    props['ior'] = 1.67
    props['spec_tint'] = mi.ScalarColor3f(.5, .3, .2)
    _, shader = _import(mi_addon, props)
    assert shader.bl_idname == 'ShaderNodeBsdfPrincipled'
    assert shader.inputs['Thin Wall'].default_value
    assert shader.inputs['IOR'].default_value == pytest.approx(1.67)
    assert shader.inputs['Transmission Weight'].default_value == 1.
    assert shader.inputs['Specular Tint'].default_value[:3] == pytest.approx([.5, .3, .2])


def test_thin_subsurface_is_principled(hsr_cuda_scene, mi_addon):
    import mitsuba as mi
    props = mi.Properties('blender_principled')
    props['cycles_tables'] = True
    props['thin_subsurface'] = .7
    props['thin_subsurface_anisotropy'] = -.35
    _, shader = _import(mi_addon, props)
    assert shader.inputs['Thin Wall'].default_value
    assert shader.inputs['Subsurface Weight'].default_value == pytest.approx(.7)
    assert shader.inputs['Subsurface Anisotropy'].default_value == pytest.approx(-.35)
    assert shader.inputs['Transmission Weight'].default_value == 0.


@pytest.mark.parametrize('kind', ['glossy', 'metallic'])
@pytest.mark.parametrize('enabled', [True, False])
def test_reflection_correction(hsr_cuda_scene, mi_addon, kind, enabled):
    import mitsuba as mi
    props = mi.Properties('blender_' + kind)
    props['bump_map_correction'] = enabled
    mat, _ = _import(mi_addon, props)
    assert mat.cycles.use_bump_map_correction is enabled


@pytest.mark.parametrize('first,second', [(True, False), (False, True), (False, None)])
def test_mixed_correction(hsr_cuda_scene, mi_addon, first, second):
    import mitsuba as mi
    converter = importlib.import_module(f'{mi_addon}.convert.importer.materials')
    props = mi.Properties('blendbsdf')
    nodes, warnings = [], []
    for i, (plugin, flag) in enumerate([('blender_glossy', first), ('blender_principled', second)]):
        child = mi.Properties(plugin)
        if flag is not None:
            child['bump_map_correction'] = flag
        nodes.append(SimpleNamespace(type=mi.ObjectType.BSDF, props=child))
        props[f'bsdf_{i}'] = mi.Properties.ResolvedReference(i)
    context = SimpleNamespace(mi_state=SimpleNamespace(nodes=nodes),
                              log=lambda msg, level: warnings.append(msg))
    mat = converter.convert_material(context, props)
    assert not mat.cycles.use_bump_map_correction
    if second is None:
        assert not warnings
    else:
        assert len(warnings) == 1 and 'Conflicting bump corrections' in warnings[0]
