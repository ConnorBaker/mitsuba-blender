"""Check the actual CUDA variant and Dr.Jit backend used for rendering."""

DEFAULT_VARIANT = 'cuda_ad_rgb'


def activate_cuda(variant=DEFAULT_VARIANT):
    import mitsuba as mi
    import drjit as dr

    if not variant.startswith('cuda_') or variant not in mi.variants():
        raise RuntimeError(f'Mitsuba needs an available CUDA variant. Requested {variant!r}.')
    mi.set_variant(variant)
    if (mi.variant() != variant or dr.backend_v(mi.Float) != dr.JitBackend.CUDA
            or not dr.has_backend(dr.JitBackend.CUDA)):
        raise RuntimeError(f'Mitsuba did not activate the required CUDA backend for {variant!r}.')
    return variant
