"""Read Blender's unflipped UVs without rounding them through 1 - (1 - v)."""


def register(mi, dr):
    from ._compat import texture_api
    base, _ = texture_api(mi)

    class BlenderUV(base):
        def __init__(self, props):
            super().__init__(props)
            self.uv_set = props.get('uv_set', '')

        def eval_3(self, si, active=True):
            if self.uv_set:
                return mi.Color3f(si.shape.eval_attribute_3(self.uv_set, si, active))
            return mi.Color3f(si.uv.x, si.uv.y, 0.0)

        if hasattr(mi, 'Texture'):
            def eval(self, si, active=True):
                return mi.UnpolarizedSpectrum(self.eval_3(si, active))

        def eval_1(self, si, active=True):
            value = self.eval_3(si, active)
            return (value[0] + value[1]) / 3.0

        def mean(self):
            return 1.0 / 3.0

        def is_spatially_varying(self):
            return True

        def to_string(self):
            return f'BlenderUV[uv_set={self.uv_set!r}]'

    if hasattr(mi, 'Texture'):
        mi.register_texture('blender_uv', BlenderUV)
    else:
        mi.register_field('blender_uv', BlenderUV)
