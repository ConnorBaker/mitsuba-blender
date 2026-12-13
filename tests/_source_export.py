"""Factory-startup source export check without registering the Blender extension.

Run from the checkout with Blender's --python-exit-code 17 and the paired
Mitsuba package and its matching Dr.Jit runtime on Blender's sys.path.
"""

from pathlib import Path
import sys
import tempfile

import bpy
import mitsuba as mi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mitsuba_blender.backend import activate_cuda

activate_cuda()

from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.plugins import register_plugins


def check():
    register_plugins()
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    assert not hasattr(scene, 'mitsuba')
    scene.render.resolution_x = 48
    scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.cycles.film_transparent_glass = False
    scene.cycles.max_bounces = 2
    scene.cycles.samples = 4
    scene.cycles.pixel_filter_type = 'BOX'
    scene.cycles.diffuse_bounces = 0
    bpy.context.view_layer.update()
    with tempfile.TemporaryDirectory() as directory:
        for paired in (None, True):
            converter = SceneConverter(render=True, fail_on_scene_loss=True,
                                       use_cycles_surface=paired)
            converter.set_path(str(Path(directory) / str(paired) / 'scene.xml'))
            converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
            data = converter.scene_dict()
            material = data['mat-Material']
            assert material['type'] == ('blender_principled' if paired else 'twosided')
            loaded = mi.load_dict(data)
            pixels = np.array(mi.render(loaded, seed=42))
            assert pixels.shape == (32, 48, 4)
            assert np.isfinite(pixels).all() and pixels[..., :3].max() > 0
            assert pixels[..., 3].min() == 0 and pixels[..., 3].max() == 1
            print('SOURCE-SURFACE', material['type'], mi.variant(), pixels.shape)


check()
