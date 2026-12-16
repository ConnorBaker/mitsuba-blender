import tempfile
import threading

import bpy
import numpy as np
import mitsuba as mi
from ..io.exporter import SceneConverter
from . import frozen


def _make_progress_appender():
    '''Create a Mitsuba log appender that records the latest render
    progress fraction. Mitsuba reports progress through its logging API.'''

    class ProgressAppender(mi.Appender):
        def __init__(self):
            super().__init__()
            self.fraction = 0.0

        def append(self, level, text):
            pass

        def log_progress(self, progress, name, formatted, eta, ptr=None):
            self.fraction = progress

    return ProgressAppender()


def run_render(integrator, scene, sensor, test_break, update_progress,
               poll_interval=0.1):
    '''Render a scene on a worker thread while the calling thread polls
    test_break and forwards render progress to update_progress.

    Returns True when the render was canceled. Mitsuba stops at the next
    block or iteration boundary after Integrator.cancel(), so the film
    then holds the partial image accumulated up to that point.
    '''
    logger = mi.logger()
    appender = _make_progress_appender()
    old_level = logger.log_level()
    if old_level > mi.LogLevel.Info:
        # Progress records only reach appenders at Info level and below
        logger.set_log_level(mi.LogLevel.Info)
    logger.add_appender(appender)

    errors = []
    stopped = threading.Event()

    def work():
        try:
            plan = frozen.plan(integrator, sensor)
            if plan is None:
                integrator.render(scene, sensor)
            else:
                frozen.render(integrator, scene, sensor, *plan, stopped,
                              lambda fraction: setattr(appender, 'fraction', fraction))
        except Exception as e:
            errors.append(e)

    worker = threading.Thread(target=work, name='mitsuba-render')
    canceled = False
    try:
        worker.start()
        while worker.is_alive():
            worker.join(poll_interval)
            if not canceled and test_break():
                stopped.set()
                integrator.cancel()
                canceled = True
            update_progress(appender.fraction)
    finally:
        if worker.is_alive():
            stopped.set()
            integrator.cancel()
        worker.join()
        logger.remove_appender(appender)
        logger.set_log_level(old_level)

    if errors:
        raise errors[0]
    return canceled


class MitsubaRenderEngine(bpy.types.RenderEngine):

    bl_idname = "MITSUBA"
    bl_label = "Mitsuba"
    bl_use_preview = False

    def render(self, depsgraph):
        # RenderEngine objects can outlive a frame or a view layer. A
        # converter's packed indices, materials and images cannot. Even an
        # image name plus its dirty flag can describe different pixels after
        # a frame change, a second edit or loading a different blend file.
        try:
            with tempfile.TemporaryDirectory(prefix='mitsuba-blender-') as directory:
                self._render_layer(depsgraph, directory)
        except Exception as exc:
            self.error_set(str(exc))
            self.report({'ERROR'}, str(exc))
            raise

    def _render_layer(self, depsgraph, directory):
        from bpy_extras.io_utils import axis_conversion
        from ..backend import activate_cuda
        from ..convert.export.region import RenderRegion
        from ..plugins import register_plugins

        scene = depsgraph.scene
        activate_cuda(scene.mitsuba.variant)
        register_plugins()
        layer_name = depsgraph.view_layer.name
        region = RenderRegion.from_render(scene.render)
        converter = SceneConverter(render=True, fail_on_scene_loss=True)
        ctx = converter.export_ctx
        ctx.directory = directory
        ctx.blender_triangulation = scene.mitsuba.blender_triangulation
        ctx.axis_mat = axis_conversion(to_forward='-Z', to_up='Y').to_4x4()
        ctx.strict = scene.mitsuba.export_mode == 'strict'
        converter.scene_to_dict(depsgraph, render_engine=self)
        with converter.bound_scene() as mts_scene:
            sensor = mts_scene.sensors()[0]
            self.update_stats('', 'Rendering with Mitsuba')
            canceled = run_render(mts_scene.integrator(), mts_scene, sensor,
                                  self.test_break, self.update_progress)
            if canceled:
                self.report({'WARNING'}, 'Render canceled')
            self._write_render_result(sensor.film(), region, layer_name)
        if ctx.warnings:
            self.error_set(f'{len(ctx.warnings)} warning(s) during the scene '
                           'export (see the console)')

    def _write_render_result(self, film, region, layer_name):
        """Submit linear pixels for just the region of the current view layer."""
        width, height = region.crop_width, region.crop_height
        results = []
        for name, bitmap in film.bitmap(postprocess=False).split():
            channels = _pass_channels(bitmap)
            pixels = np.atleast_3d(bitmap)
            if pixels.shape[:2] != (height, width):
                raise ValueError(f'Mitsuba pass {name!r} has size {pixels.shape[:2]}, '
                                 f'expected Blender region {(height, width)}.')
            if name == '<root>':
                name = 'Combined'
                pixels = _to_rgba(pixels)
            else:
                # Blender has no two-channel passes. Declare all passes
                # before begin_result, including the one padding channel.
                self.add_pass(name, len(channels), ''.join(channels), layer=layer_name)
                if pixels.shape[2] < len(channels):
                    pixels = np.pad(pixels, ((0, 0), (0, 0), (0, 1)))
            results.append((name, np.ascontiguousarray(
                pixels[::-1].reshape(width * height, -1), dtype=np.float32)))

        # begin_result takes tile coordinates relative to the render region.
        # Blender performs the final full-frame placement when crop is off.
        result = self.begin_result(0, 0, width, height, layer=layer_name)
        if result is None:
            raise RuntimeError(f'Blender rejected render region {region!r}.')
        complete = False
        try:
            layer = result.layers[layer_name]
            for name, pixels in results:
                render_pass = layer.passes[name]
                if (len(render_pass.rect), render_pass.channels) != pixels.shape:
                    raise ValueError(
                        f'Blender pass {name!r} expects {len(render_pass.rect)} '
                        f'pixels of {render_pass.channels} channels, got {pixels.shape}.')
                render_pass.rect = pixels
            complete = True
        finally:
            self.end_result(result, cancel=not complete)


def _to_rgba(pixels):
    '''Blender's Combined pass is always RGBA. Monochrome films replicate
    their single luminance channel; a missing alpha channel is filled with
    ones. Writing a rect with fewer than four channels crashes Blender.'''
    if pixels.shape[2] in (1, 2):
        luminance = np.repeat(pixels[:, :, :1], 3, axis=2)
        pixels = np.dstack((luminance, pixels[:, :, 1:]))
    if pixels.shape[2] == 3:
        pixels = np.dstack((pixels, np.ones((*pixels.shape[:2], 1))))
    return pixels


def _pass_channels(bitmap):
    '''The per-channel identifiers to declare for a film component.
    Two-channel outputs (e.g. UV coordinates) are padded to three since
    Blender only supports 1, 3 or 4 channels per pass.'''
    channels = [f.name.split('.')[-1] for f in bitmap.struct_()]
    if len(channels) == 2:
        channels.append(next(c for c in 'AZWQ' if c not in channels))
    return channels
