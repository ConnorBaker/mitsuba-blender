"""Shared fixtures for the pytest-in-Blender suite (see tests/README.md)."""

import os
import sys

import bpy
import numpy as np
import pytest

ADDON_ID = 'mitsuba_blender'
ADDON_MODULE = f'bl_ext.user_default.{ADDON_ID}'
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

def pytest_addoption(parser):
    parser.addoption(
        '--update-refs', action='store_true', default=False,
        help='regenerate golden reference images instead of comparing')


def pytest_configure(config):
    config.addinivalue_line(
        'markers', 'slow: takes more than a few seconds, skipped by default')
    config.addinivalue_line(
        'markers', 'packaging: builds/installs the extension zip, skipped by default')


@pytest.fixture(scope='session')
def mi_addon():
    """Registers the in-repo extension inside Blender for the whole session."""
    src = os.path.join(REPO_ROOT, ADDON_ID)
    repo_dir = os.path.join(bpy.utils.user_resource('EXTENSIONS'), 'user_default')
    os.makedirs(repo_dir, exist_ok=True)
    link = os.path.join(repo_dir, ADDON_ID)

    if os.path.lexists(link):
        os.remove(link)
    if sys.platform == 'win32':
        import _winapi
        _winapi.CreateJunction(src, link)
    else:
        os.symlink(src, link, target_is_directory=True)
    bpy.ops.extensions.repo_refresh_all()

    try:
        if bpy.ops.preferences.addon_enable(module=ADDON_MODULE) != {'FINISHED'}:
            pytest.fail(f'Cannot enable the {ADDON_MODULE} extension')
        addon_module = sys.modules[ADDON_MODULE]
        prefs = sys.modules[f'{ADDON_MODULE}.preferences']
        if prefs.mitsuba_version is None:
            pytest.fail('Extension failed to initialize Mitsuba: '
                        f'{addon_module.init_error}')
        yield ADDON_MODULE
        if ADDON_MODULE in bpy.context.preferences.addons:
            bpy.ops.preferences.addon_disable(module=ADDON_MODULE)
    finally:
        if os.path.lexists(link):
            os.remove(link)


@pytest.fixture
def fresh_scene():
    """Resets Blender to the factory startup scene."""
    bpy.ops.wm.read_homefile()
    return bpy.context.scene


@pytest.fixture(scope='session')
def jit_variant(mi_addon):
    """Name of a JIT variant with the addon's plugins registered. Exported
    scenes bake the display transform into a ``filmic`` postprocess, which
    scalar variants cannot load."""
    from bl_ext.user_default.mitsuba_blender.backend import activate_cuda
    variant = activate_cuda()
    sys.modules[mi_addon].plugins.register_plugins()
    return variant


@pytest.fixture(scope='session')
def render_dict(mi_addon):
    """Loads a Mitsuba scene dict and renders it, returning a numpy array."""
    import mitsuba as mi

    def _render(scene_dict, spp=4, seed=0):
        from bl_ext.user_default.mitsuba_blender.backend import activate_cuda
        activate_cuda()
        scene = mi.load_dict(scene_dict)
        return np.array(mi.render(scene, spp=spp, seed=seed))

    return _render


@pytest.fixture(scope='session')
def compare_images():
    """Asserts that two images match in mean value and RMSE."""

    def _compare(img, ref, mean_tol=0.01, rmse_tol=0.05):
        img = np.asarray(img, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        assert img.shape == ref.shape, \
            f'image shape {img.shape} != reference shape {ref.shape}'
        diff = img - ref
        mean_err = float(np.abs(diff.mean()))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        assert mean_err <= mean_tol, \
            f'mean error {mean_err:.6f} exceeds tolerance {mean_tol}'
        assert rmse <= rmse_tol, \
            f'RMSE {rmse:.6f} exceeds tolerance {rmse_tol}'

    return _compare



@pytest.fixture
def export_ctx(mi_addon, tmp_path):
    import mitsuba as mi, sys
    mi.set_variant('scalar_rgb')
    converter = sys.modules[mi_addon].io.exporter.SceneConverter(render=False)
    converter.export_ctx.directory = str(tmp_path)
    return converter.export_ctx


@pytest.fixture
def unavailable_brick(mi_addon, monkeypatch):
    """Exercise unsupported sockets independently of installed plugins."""
    from bl_ext.user_default.mitsuba_blender.convert.export.materials import _resolve
    monkeypatch.delitem(_resolve._texture_converters, 'TEX_BRICK', raising=False)


@pytest.fixture
def hsr_cuda_scene(mi_addon, fresh_scene, monkeypatch):
    """Small paired-renderer scene shared by the direct and F12 checks."""
    from bl_ext.user_default.mitsuba_blender.backend import activate_cuda
    monkeypatch.delenv('MITSUBA_BLENDER_ALLOW_LOSS', raising=False)
    variant = activate_cuda()
    addon = sys.modules[mi_addon]
    addon.plugins.register_plugins()
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x, scene.render.resolution_y = 64, 48
    scene.render.resolution_percentage = 100
    scene.render.use_border = scene.render.use_motion_blur = False
    scene.render.film_transparent = False
    scene.cycles.film_transparent_glass = False
    scene.cycles.samples = 4
    scene.cycles.max_bounces = 2
    scene.cycles.pixel_filter_type = 'BOX'
    scene.mitsuba.variant = variant
    scene.mitsuba.available_integrators.path.max_depth = 4
    scene.camera.data.mitsuba.samplers.independent.sample_count = 4
    scene.camera.data.mitsuba.active_rfilter = 'box'
    scene.camera.location = (0, 0, 6)
    scene.camera.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()
    return addon.io.exporter, scene


@pytest.fixture
def scalar_plugin_metadata(mi_addon):
    """Isolate plugin-registration probes that inspect the scalar registry."""
    import mitsuba as mi
    start = mi.variant()
    try:
        mi.set_variant('scalar_rgb')
        yield
    finally:
        mi.set_variant(start)
