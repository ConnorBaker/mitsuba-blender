"""Material- and world-side fixes ported from the HSR fork branch.

  140a009  a linked Volume socket is a REFUSAL, not a socket to read past
  a6557cd  a material that does not shade with nodes exported one-sided
  41c0f71  Cycles attenuates the Principled emission lobe by Alpha
  5e74b37  `node.inputs[name]` is not total over the sockets you can SEE
"""

import importlib

import bpy
import pytest
from bpy_extras.io_utils import axis_conversion


@pytest.fixture(scope='session')
def materials(mi_addon):
    return importlib.import_module(
        f'{mi_addon}.convert.export.materials')


@pytest.fixture(scope='session')
def world(mi_addon):
    return importlib.import_module(f'{mi_addon}.convert.export.world')


@pytest.fixture(scope='session')
def convert(mi_addon):
    return importlib.import_module(f'{mi_addon}.convert')


@pytest.fixture(scope='session')
def compat(mi_addon):
    return importlib.import_module(f'{mi_addon}.compat')


@pytest.fixture
def export_ctx(mi_addon, tmp_path):
    from bl_ext.user_default.mitsuba_blender.backend import activate_cuda
    activate_cuda()
    module = importlib.import_module(f'{mi_addon}.io.exporter.export_context')
    ctx = module.ExportContext()
    ctx.directory = str(tmp_path)
    ctx.axis_mat = axis_conversion(to_forward='-Z', to_up='Y').to_4x4()
    return ctx


# ------------------------------------------------------------- a6557cd item 8

class _NodelessMaterial:
    """A material that does not shade with a node tree.

    Built as a stub rather than with `bpy.data.materials.new(...)` on
    purpose: on Blender 5.2 the deprecated flag's WRITES DO NOTHING and its
    reads are always True (see `compat.uses_nodes`), so there is no longer
    any way to ask Blender for a material in this state -- while
    `compat.uses_nodes` still selects the branch on `node_tree is None`,
    which a linked or imported material can be. `tests/roundtrip/
    test_mesh_export.py` and `test_mesh_import.py` both branch on exactly
    that, so the state is reachable, just not constructible here.
    """

    name = 'Plain'
    node_tree = None

    def __init__(self, diffuse_color):
        self.original = self
        self.name_full = self.name
        self.diffuse_color = diffuse_color


def test_the_nodeless_stub_really_selects_that_branch(compat):
    """The premise. Without it this file could be testing a branch the
    exporter never takes for the object it is handed."""
    assert not compat.uses_nodes(_NodelessMaterial((0.2, 0.4, 0.6, 1.0)))
    assert compat.uses_nodes(bpy.data.materials['Material'])


def test_node_access_avoids_deprecated_switches(compat, fresh_scene):
    import warnings

    # Older lights can still start with their node tree switched off.
    for owner in (bpy.data.materials['Material'], fresh_scene.world, bpy.data.lights['Light']):
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            assert compat.ensure_node_tree(owner) is not None
            assert compat.uses_nodes(owner)


def test_non_node_material_is_twosided(materials, fresh_scene, export_ctx):
    """Blender shades such a material on BOTH faces; Mitsuba's `diffuse` is
    one-sided and returns black on a backface."""
    result = materials.convert_material(
        export_ctx, _NodelessMaterial((0.2, 0.4, 0.6, 1.0)))
    assert result['emitter'] is None
    assert result['bsdf']['type'] == 'twosided'
    inner = result['bsdf']['bsdf']
    assert inner['type'] == 'diffuse'
    assert inner['reflectance']['value'] == pytest.approx([0.2, 0.4, 0.6])


def test_the_twosided_wrapper_is_loadable(materials, fresh_scene, export_ctx):
    """A dict-shape assertion can pass on a dict Mitsuba refuses."""
    import mitsuba as mi
    result = materials.convert_material(
        export_ctx, _NodelessMaterial((0.2, 0.4, 0.6, 1.0)))
    assert mi.load_dict(result['bsdf']) is not None


# ------------------------------------------------------------- 140a009

def _link_a_volume(tree):
    out = tree.get_output_node('CYCLES')
    vol = tree.nodes.new('ShaderNodeVolumePrincipled')
    tree.links.new(vol.outputs['Volume'], out.inputs['Volume'])
    return out


def test_linked_material_volume_socket_is_refused(materials, compat,
                                                  fresh_scene, export_ctx):
    """The `path` integrator this exporter emits does not transport through
    media, so reading past a linked Volume renders a scene the user did not
    describe -- silently, at the surface's albedo."""
    mat = bpy.data.materials.new('Volumetric')
    _link_a_volume(compat.ensure_node_tree(mat))

    result = materials.convert_material(export_ctx, mat)
    assert any('Volume' in w for w in export_ctx.warnings), export_ctx.warnings
    assert result['bsdf'] == materials.ERROR_BSDF


def test_material_without_a_volume_still_converts(materials, fresh_scene,
                                                  export_ctx):
    """The CONTROL. A guard that refused every material would satisfy the
    test above."""
    result = materials.convert_material(export_ctx,
                                        bpy.data.materials['Material'])
    assert export_ctx.warnings == [], export_ctx.warnings
    assert result['bsdf'] != materials.ERROR_BSDF


def test_linked_world_volume_socket_is_refused(world, convert, compat,
                                               fresh_scene, export_ctx):
    b_world = bpy.data.worlds.new('VolumetricWorld')
    _link_a_volume(compat.ensure_node_tree(b_world))
    with pytest.raises(convert.ConversionError) as e:
        world.convert_world(export_ctx, b_world, ignore_background=False)
    assert 'Volume' in str(e.value)


def test_world_without_a_volume_still_converts(world, fresh_scene,
                                               export_ctx):
    """The CONTROL for the world half."""
    params = world.convert_world(export_ctx, fresh_scene.world,
                                 ignore_background=False)
    assert params is not None and params['type'] == 'constant'


# ------------------------------------------------------------- 5e74b37

def _env_world(tmp_path, mode):
    b_world = bpy.data.worlds.new(f'EnvWorld{mode}')
    b_world.use_nodes = True
    tree = b_world.node_tree
    background = tree.nodes['Background']

    image = bpy.data.images.new(f'env{mode}', 8, 4, float_buffer=True)
    image.filepath_raw = str(tmp_path / f'env{mode}.exr')
    image.file_format = 'OPEN_EXR'
    image.save()

    env = tree.nodes.new('ShaderNodeTexEnvironment')
    env.image = image
    tree.links.new(env.outputs['Color'], background.inputs['Color'])

    mapping = tree.nodes.new('ShaderNodeMapping')
    mapping.vector_type = mode
    coord = tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(coord.outputs['Generated'], mapping.inputs['Vector'])
    tree.links.new(mapping.outputs['Vector'], env.inputs['Vector'])
    return b_world, mapping


@pytest.mark.parametrize('mode', ['VECTOR', 'NORMAL'])
def test_world_mapping_mode_is_named_not_a_socket(world, convert, fresh_scene,
                                                  export_ctx, tmp_path, mode):
    """A Mapping node in Vector/Normal mode still LISTS `Location` and raises
    KeyError on subscript, so subscripting before the mode dispatch made the
    refusal unreachable for exactly the two modes it names -- and reported a
    socket name where the reason is a mode."""
    b_world, mapping = _env_world(tmp_path, mode)

    # the premise, re-measured here rather than asserted from the fork's
    # commit message: the socket is LISTED but not subscriptable in this mode
    assert 'Location' in [s.name for s in mapping.inputs]
    with pytest.raises(KeyError):
        mapping.inputs['Location']

    with pytest.raises(convert.ConversionError) as e:
        world.convert_world(export_ctx, b_world, ignore_background=False)
    msg = str(e.value)
    assert mode in msg, msg
    assert 'Location' not in msg, msg


@pytest.mark.parametrize('mode', ['TEXTURE', 'POINT'])
def test_supported_mapping_modes_still_export(world, fresh_scene, export_ctx,
                                              tmp_path, mode):
    """The CONTROL: a guard that refused every Mapping node would pass the
    two tests above."""
    b_world, _ = _env_world(tmp_path, mode)
    params = world.convert_world(export_ctx, b_world, ignore_background=False)
    assert params['type'] == 'envmap'
    assert 'to_world' in params


# ------------------------------------------------------------- 41c0f71

def _emissive_principled(alpha, strength=1.0, color=(1.0, 1.0, 1.0)):
    mat = bpy.data.materials.new(f'Emissive_{alpha}_{strength}')
    mat.use_nodes = True
    node = mat.node_tree.nodes['Principled BSDF']
    node.inputs['Emission Strength'].default_value = strength
    node.inputs['Emission Color'].default_value = (*color, 1.0)
    node.inputs['Alpha'].default_value = alpha
    return mat


@pytest.mark.parametrize('alpha', [1.0, 0.5, 0.25])
def test_emission_is_attenuated_by_alpha(materials, fresh_scene, export_ctx,
                                         alpha):
    """Cycles multiplies the Principled emission by Alpha. Mitsuba's `area`
    emitter emits from the WHOLE shape whatever the BSDF does, and the
    `mask` built from Alpha wraps only the BSDF -- so a half-transparent
    emissive material rendered at full radiance."""
    emitter = materials.convert_material(
        export_ctx, _emissive_principled(alpha))['emitter']
    assert emitter is not None, export_ctx.warnings
    assert emitter['radiance']['value'] == pytest.approx([alpha] * 3)


def test_fully_transparent_emitter_is_dropped(materials, fresh_scene,
                                              export_ctx):
    result = materials.convert_material(export_ctx,
                                        _emissive_principled(0.0))
    assert result['emitter'] is None


def test_opaque_emitter_keeps_its_strength(materials, fresh_scene,
                                           export_ctx):
    """The CONTROL for the two above: a rule that dropped every emitter, or
    scaled every radiance to zero, would satisfy them."""
    emitter = materials.convert_material(
        export_ctx, _emissive_principled(1.0, strength=3.0))['emitter']
    assert emitter is not None
    assert emitter['radiance']['value'] == pytest.approx([3.0] * 3)
