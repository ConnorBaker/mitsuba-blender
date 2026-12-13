'''Render the default cube through F12 in every selectable CUDA variant.'''

import bpy
import numpy as np
import pytest

import mitsuba


def _selectable_variants():
    return [v for v in mitsuba.variants() if v.startswith('cuda_')]


@pytest.fixture(autouse=True)
def _restore_variant():
    yield
    mitsuba.set_variant('cuda_ad_rgb')


@pytest.mark.slow
@pytest.mark.parametrize('variant', _selectable_variants())
def test_f12_renders_in_variant(variant, mi_addon, fresh_scene, tmp_path):
    from bl_ext.user_default.mitsuba_blender.backend import activate_cuda
    activate_cuda(variant)

    scene = fresh_scene
    scene.render.engine = 'MITSUBA'
    scene.mitsuba.variant = variant
    scene.render.resolution_x = 32
    scene.render.resolution_y = 32
    scene.render.filepath = str(tmp_path / f'{variant}.exr')
    scene.render.image_settings.file_format = 'OPEN_EXR'

    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}

    render = bpy.data.images.load(scene.render.filepath)
    pixels = np.array(render.pixels[:]).reshape(-1, 4)
    assert np.all(np.isfinite(pixels))
    # The default cube under the default light is neither black nor uniform
    assert pixels[:, :3].max() > 0.01
    assert pixels[:, :3].std() > 1e-4
