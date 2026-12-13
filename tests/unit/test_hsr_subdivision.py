"""Only the last render-enabled adaptive Subsurf invokes the Cycles dicer."""

import bpy
import pytest

from test_hsr_render_features import _export


@pytest.mark.parametrize("mode", ["active", "viewport_only", "nonfinal", "disabled"])
def test_adaptive_geometry_loss(hsr_cuda_scene, tmp_path, mode):
    exporter, _ = hsr_cuda_scene
    cube = bpy.data.objects["Cube"]
    md = cube.modifiers.new("Surface", 'SUBSURF')
    md.use_adaptive_subdivision = mode != "disabled"
    md.show_render = mode != "viewport_only"
    if mode == "nonfinal":
        cube.modifiers.new("Normals", "WEIGHTED_NORMAL")
    if mode == "active":
        with pytest.raises(exporter.export_context.ExportLoss) as caught:
            _export(exporter, tmp_path)
        assert caught.value.key == "adaptive_subdivision"
    else:
        converter = _export(exporter, tmp_path)
        assert not any("adaptive_subdivision" in w for w in converter.export_ctx.warnings)
