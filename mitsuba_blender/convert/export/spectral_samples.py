"""Common sampled-spectrum validation and Mitsuba field serialization."""

import math
from ctypes import c_float

from .. import ConversionError

FLOAT_MAX = 3.40282346e38


def spectral_samples(data, label):
    try:
        if any(isinstance(data[key], (str, bytes)) for key in ('wavelengths_nm', 'values')):
            raise ValueError
        # Irregular spectra on CUDA require distinct knots after float32 conversion.
        wavelengths = tuple(c_float(float(w)).value for w in data['wavelengths_nm'])
        values = tuple(map(float, data['values']))
    except (TypeError, ValueError, OverflowError) as error:
        raise ConversionError(f'{label} wavelengths and values must be numeric sequences.') from error
    if (len(wavelengths) < 2 or len(wavelengths) != len(values)
            or not all(math.isfinite(w) and w > 0. for w in wavelengths)
            or any(a >= b for a, b in zip(wavelengths, wavelengths[1:]))):
        raise ConversionError(f'{label} require matching, strictly increasing positive wavelength knots.')
    return wavelengths, values


def irregular_spectrum(wavelengths, values, label):
    values = tuple(c_float(v).value for v in values)
    integral = sum((a + b) * .5 * (xb - xa)
                   for a, b, xa, xb in zip(values, values[1:], wavelengths, wavelengths[1:]))
    if not 1.17549435e-38 <= integral <= FLOAT_MAX or max(values) > FLOAT_MAX:
        raise ConversionError(f'{label} spectrum is outside the finite float32 sampling range.')
    return {'type': 'irregular', 'wavelengths': ' '.join(map(str, wavelengths)),
            'values': ' '.join(map(str, values))}
