"""Require a real CUDA backend through factory defaults, XML import and F12."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from test_hsr_render_features import _f12


def _assert_cuda():
    import drjit as dr
    import mitsuba as mi

    assert mi.variant() == 'cuda_ad_rgb'
    assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    assert dr.has_backend(dr.JitBackend.CUDA)


def test_cuda_settings(mi_addon, fresh_scene):
    from bl_ext.user_default.mitsuba_blender.backend import activate_cuda
    from bl_ext.user_default.mitsuba_blender.io.importer.renderer import init_mitsuba_variant

    assert fresh_scene.mitsuba.variant == 'cuda_ad_rgb'
    assert activate_cuda() == 'cuda_ad_rgb'
    _assert_cuda()
    with pytest.raises(RuntimeError, match='available CUDA variant'):
        activate_cuda('scalar_rgb')
    ctx = SimpleNamespace(import_render_settings=True, bl_scene=fresh_scene)
    assert init_mitsuba_variant(ctx)
    assert fresh_scene.mitsuba.variant == 'cuda_ad_rgb'
    _assert_cuda()


def test_cuda_f12(mi_addon, hsr_cuda_scene, tmp_path, monkeypatch):
    _, scene = hsr_cuda_scene
    scene.render.engine = 'MITSUBA'
    final = sys.modules[mi_addon].engine.final
    run = final.run_render
    calls = []

    def verified(*args, **kwargs):
        _assert_cuda()
        calls.append(True)
        return run(*args, **kwargs)

    monkeypatch.setattr(final, 'run_render', verified)
    result = _f12(scene, tmp_path / 'cuda.exr')
    assert calls == [True]
    assert np.isfinite(result).all() and result.max() > 0.
    _assert_cuda()
