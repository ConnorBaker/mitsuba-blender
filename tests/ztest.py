"""Statistical z-test comparison of two rendered Mitsuba scenes.

The scenes must wrap their integrator in a `moment` integrator so that a
variance estimate is available for the test statistic.
"""

import os

import numpy as np


class MitsubaSceneRenderer:

    def _bitmap_extract(self, bmp, require_variance=True):
        """Extract mean and variance images from moment integrator AOVs."""
        mean, variance, _ = self._moments(bmp, require_variance)
        return mean, variance

    def _moments(self, bmp, require_variance=True):
        from mitsuba import Bitmap, Struct
        split = bmp.split()
        if len(split) == 1:
            if require_variance:
                raise RuntimeError(
                    'Could not extract variance image from bitmap. '
                    'Did you wrap the integrator into a `moment` integrator?\n{}'.format(bmp))
            b_root = split[0][1]
            if b_root.channel_count() >= 3 and b_root.pixel_format() != Bitmap.PixelFormat.XYZ:
                b_root = b_root.convert(Bitmap.PixelFormat.XYZ, Struct.Type.Float32, False)
            return np.array(b_root, copy=True), None, b_root.pixel_format()
        layers = dict(split)
        if 'm2' in layers and '<root>' in layers:
            # Current films write moments in the film's native channels.
            first, second = layers['<root>'], layers['m2']
        else:
            # Earlier moment integrators used a named XYZ pair.
            pairs = [(layers[name[3:]], value) for name, value in split
                     if name.startswith('m2_') and name[3:] in layers]
            if len(pairs) != 1:
                raise ValueError(f'Expected one moment pair in {list(layers)}')
            first, second = pairs[0]

        # A linear color transform of the second moment would also need
        # cross moments. Run the statistical test in the original basis.
        if first.pixel_format() != second.pixel_format():
            raise ValueError('First and second moments use different channels')
        fmt = first.pixel_format()
        if fmt in (Bitmap.PixelFormat.RGB, Bitmap.PixelFormat.RGBA):
            basis = Bitmap.PixelFormat.RGB
        elif fmt in (Bitmap.PixelFormat.XYZ, Bitmap.PixelFormat.XYZA):
            basis = Bitmap.PixelFormat.XYZ
        else:
            raise ValueError(f'Unsupported moment format {fmt}')
        img = np.array(first, copy=True)[..., :3]
        img_m2 = np.array(second, copy=False)[..., :3]
        return img, img_m2 - img * img, basis

    def render_scene(self, scene_file, **kwargs):
        from mitsuba import load_file

        scene = load_file(scene_file, **kwargs)
        scene.integrator().render(scene, seed=0, develop=False)

        bmp = scene.sensors()[0].film().bitmap()
        return self._moments(bmp)


class MitsubaRenderTester:
    def __init__(self, mitsuba_scene_renderer):
        self.scene_renderer = mitsuba_scene_renderer

    def z_test(self, mean, sample_count, reference, reference_var):
        """Implementation of the Z-test statistical test"""
        import drjit as dr
        from drjit.scalar import ArrayXf as Float
        # Sanitize the variance images
        reference_var = np.maximum(reference_var, 1e-4)

        # Compute Z statistic
        z_stat = np.abs(mean - reference) * np.sqrt(sample_count / reference_var)

        # Cumulative distribution function of the standard normal distribution
        def stdnormal_cdf(x):
            shape = x.shape
            cdf = (1.0 - dr.erf(-Float(x.flatten()) / dr.sqrt(2.0))) * 0.5
            return np.array(cdf).reshape(shape)

        # Compute p-value
        p_value = 2.0 * (1.0 - stdnormal_cdf(z_stat))

        return p_value

    def to_rgb_bmp(self, arr, pixel_format):
        """Convert the mean image to RGB for the diagnostic output"""
        from mitsuba import Bitmap, Struct
        bmp = Bitmap(np.ascontiguousarray(arr), pixel_format)
        return bmp.convert(Bitmap.PixelFormat.RGB, Struct.Type.Float32, False)

    def compare_scenes(self, xml_ref, xml_out, spp, resolution, output_dir, significance_level=0.01):
        from mitsuba import Bitmap

        pixel_count = resolution[0] * resolution[1]
        ref_img, ref_img_var, ref_fmt = self.scene_renderer.render_scene(xml_ref, spp=spp, resx=resolution[0], resy=resolution[1])
        img, _, fmt = self.scene_renderer.render_scene(xml_out, spp=spp, resx=resolution[0], resy=resolution[1])

        if fmt != ref_fmt:
            raise ValueError(f'Incompatible moment formats {ref_fmt} and {fmt}')
        p_value = self.z_test(img, spp, ref_img, ref_img_var)

        # Apply the Sidak correction term, since we'll be conducting multiple independent
        # hypothesis tests. This accounts for the fact that the probability of a failure
        # increases quickly when several hypothesis tests are run in sequence.
        alpha = 1.0 - (1.0 - significance_level) ** (1.0 / pixel_count)

        success = (p_value > alpha)

        ref_img_bmp = self.to_rgb_bmp(ref_img, ref_fmt)
        img_bmp = self.to_rgb_bmp(img, fmt)
        err_bmp = 0.02 * np.array(img_bmp)
        err_bmp[~success] = 1.0
        err_bmp = Bitmap(err_bmp)

        ref_img_bmp.write(os.path.join(output_dir, 'ref.exr'))
        img_bmp.write(os.path.join(output_dir, 'out.exr'))
        err_bmp.write(os.path.join(output_dir, 'err.exr'))

        return np.count_nonzero(success) / 3 >= 0.9975 * pixel_count
