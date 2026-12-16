"""Bound CUDA wavefronts and replay equal-size RGB passes in Blender."""

from math import prod

import drjit as dr
import mitsuba as mi

_MAX_WAVEFRONT = 1 << 23


def plan(integrator, sensor):
    if (mi.variant() != 'cuda_ad_rgb' or not isinstance(integrator, mi.SamplingIntegrator)
            or integrator.class_name() != 'PathIntegrator'
            or not hasattr(integrator, 'footprint_sample_count')):
        return None
    sampler = sensor.sampler()
    film = sensor.film()
    if sampler.class_name() != 'IndependentSampler' or film.rfilter().is_box_filter():
        return None

    border = film.rfilter().border_size() if film.sample_border() else 0
    lanes = prod(size + 2 * border for size in film.crop_size())
    count = sampler.sample_count()
    pass_count = _MAX_WAVEFRONT // lanes
    if 0 < pass_count < count:
        return count, pass_count
    return None


def render(integrator, scene, sensor, sample_count, pass_count, stop, progress):
    sampler = sensor.sampler()
    film = sensor.film()
    previous_footprint = integrator.footprint_sample_count
    previous_samples = sampler.sample_count()
    fields = dr.zeros(mi.FieldPtr, 1)

    def record(count):
        def pass_at(seed):
            integrator.render(scene, sensor, seed, count, False, False)
            storage = film.storage()
            dr.eval(storage)
            return storage
        return dr.freeze(pass_at, state_fn=lambda seed: fields)

    total, processed = None, 0
    integrator.footprint_sample_count = previous_footprint or sample_count
    try:
        replay = record(pass_count)
        for number, start in enumerate(range(0, sample_count, pass_count)):
            count = min(pass_count, sample_count - start)
            if count != pass_count:
                replay = record(count)
            seed = dr.opaque(mi.UInt32, (number * 0x9E3779B9) & 0xFFFFFFFF)
            raw = replay(seed)
            total = raw if total is None else total + raw
            dr.eval(total)
            # Keep cancellation bounded by one submitted wavefront.
            dr.sync_thread()
            processed += count
            progress(processed / sample_count)
            if stop.is_set():
                break

        film.clear()
        film.put_block(mi.ImageBlock(total, offset=mi.ScalarPoint2i(film.crop_offset())))
    finally:
        integrator.footprint_sample_count = previous_footprint
        sampler.set_sample_count(previous_samples)
