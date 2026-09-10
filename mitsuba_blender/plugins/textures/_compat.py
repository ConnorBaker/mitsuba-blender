"""Resolve the active variant's texture API inside each registration factory."""


def texture_api(mi):
    if hasattr(mi, 'Texture'):
        return mi.Texture, mi.Texture

    class SurfaceColor(mi.Field):
        """Argument-free surface field with a three-channel output."""

        def out_type(self):
            return mi.FieldValueType.Color3

        def domain(self):
            return mi.FieldDomain.Surface

        def out_dim(self):
            return 3

        def args_dim(self):
            return 0

        def supports_scalar(self):
            return True

        def supports_jit(self):
            return True

        def supports_surface_queries(self):
            return True

        def supports_interaction_queries(self):
            return False

        def eval_color3(self, si, active=True):
            return self.eval_3(si, active)

    return SurfaceColor, mi.Field


def register(mi, dr):
    """Module discovery also visits this shared helper."""
