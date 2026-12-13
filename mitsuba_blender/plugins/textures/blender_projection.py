"""Blender Image Texture projections evaluated in the material coordinate system.

The face signs and blend zones follow Cycles kernel/svm/image.h. The projection
is separate from filtering, image extension and alpha, which stay on the image.
"""


def register(mi, dr):
    from ._compat import texture_api
    base, _ = texture_api(mi)

    class BlenderProjection(base):
        def __init__(self, props):
            super().__init__(props)
            self.mode = props.get('projection')
            if self.mode not in ('BOX', 'SPHERE', 'TUBE'):
                raise ValueError(f'Unsupported image projection {self.mode!r}')
            self.vector = props.get_unbounded_texture('vector')
            self.image = props.get_texture('image')
            if self.mode == 'BOX':
                self.normal = props.get('normal_attribute')
                self.blend = float(props.get('blend', 0.))
                if not 0. <= self.blend <= 1.:
                    raise ValueError('Box projection blend must be between 0 and 1.')

        def _weights(self, normal):
            n = dr.abs(normal)
            n /= dr.maximum(dr.sum(n), 1.e-30)
            a, b, c = n.x, n.y, n.z
            blend = self.blend
            limit = (1. + blend) / 2.
            x, y, z = mi.Vector3f(1., 0., 0.), mi.Vector3f(0., 1., 0.), mi.Vector3f(0., 0., 1.)
            if blend == 0.:
                # With no blend Cycles assigns ties to the X face.
                mixed = x
            else:
                def edge(u, v, first, second):
                    t = u / dr.maximum(u + v, 1.e-30)
                    return dr.lerp(second, first, dr.clip((t - (1. - limit)) / blend, 0., 1.))
                # A central triangle (all three faces), three strips where
                # one channel drops out, and three single-face regions.
                mixed = ((2. - limit) * n + (limit - 1.)) / blend
                mixed = dr.select(b < (1. - limit) * (a + c), edge(a,c,x,z), mixed)
                mixed = dr.select(a < (1. - limit) * (b + c), edge(b,c,y,z), mixed)
                mixed = dr.select(c < (1. - limit) * (a + b), edge(a,b,x,y), mixed)
            mixed = dr.select(c > limit * (c + dr.maximum(a,b)), z, mixed)
            mixed = dr.select(b > limit * (b + dr.maximum(c,a)), y, mixed)
            return dr.select(a > limit * (a + dr.maximum(b,c)), x, mixed)

        def eval_3(self, si, active=True):
            p = mi.Vector3f(self.vector.eval_3(si, active))

            def sample(u, v, mask):
                local = mi.SurfaceInteraction3f(si)
                local.uv = mi.Point2f(u, 1. - v)
                return self.image.eval_3(local, mask)

            if self.mode == 'BOX':
                # Mesh corners store the object's untransformed shading
                # normals. Interpolation commutes with a linear transform,
                # but not with normalizing each vertex after a stretch.
                n = mi.Vector3f(si.shape.eval_attribute_3(self.normal, si, active))
                n = dr.select(si.wi.z < 0., -n, n)
                w = self._weights(n)
                faces = ((dr.select(n.x < 0., 1. - p.y, p.y), p.z),
                         (dr.select(n.y > 0., 1. - p.x, p.x), p.z),
                         (dr.select(n.z > 0., 1. - p.y, p.y), p.x))
                result = mi.Color3f(0.)
                for i, (u, v) in enumerate(faces):
                    mask = mi.Mask(active) & (w[i] > 0.)
                    result += dr.select(mask, w[i] * sample(u, v, mask), 0.)
                return result

            q = 2. * p - 1.
            off_axis = (q.x != 0.) | (q.y != 0.)
            # Avoid evaluating atan2(0,0) or an invalid inverse cosine,
            # including masked lanes during automatic differentiation.
            angle = dr.atan2(q.x, dr.select(off_axis, q.y, 1.))
            u = dr.select(off_axis, .5 - angle / (2. * dr.pi), 0.)
            if self.mode == 'TUBE':
                v = dr.select(off_axis, p.z, 0.)
            else:
                r2 = dr.squared_norm(q)
                cosine = q.z * dr.rsqrt(dr.select(r2 > 0., r2, 1.))
                v = dr.select(r2 > 0., 1. - dr.safe_acos(cosine) / dr.pi, 0.)
            return sample(u, v, active)

        if hasattr(mi, 'Texture'):
            def eval(self, si, active=True):
                return mi.UnpolarizedSpectrum(self.eval_3(si, active))

        def eval_1(self, si, active=True):
            return mi.luminance(self.eval_3(si, active))

        def traverse(self, cb):
            cb.put('vector', self.vector, mi.ParamFlags.Differentiable)
            cb.put('image', self.image, mi.ParamFlags.Differentiable)

        def mean(self):
            return self.image.mean()

        def is_spatially_varying(self):
            return True

        def to_string(self):
            return f'BlenderProjection[mode={self.mode}, vector={self.vector}, image={self.image}]'

    if hasattr(mi, 'Texture'):
        mi.register_texture('blender_projection', BlenderProjection)
    else:
        mi.register_field('blender_projection', BlenderProjection)
