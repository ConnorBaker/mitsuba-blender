"""Exercise the actual OpenVDB library, including affine sample locations."""
import json
import math
import struct
import subprocess
from pathlib import Path

subprocess.run(["./fixture", "test.vdb"], check=True)


def extract(grid, limit=45, *args):
    return subprocess.run(
        ["./mi-vdb-density", "test.vdb", grid, "samples.f32", str(limit), *args],
        text=True, capture_output=True,
    )


run = extract("density")
assert run.returncode == 0, run.stderr
metadata = json.loads(run.stdout)
assert metadata["shape_zyx"] == [3, 3, 5] and metadata["max"] == 2
samples = struct.unpack("=45f", Path("samples.f32").read_bytes())
assert samples[21:24] == (0.25, 0.0, 2.0) and sum(samples) == 2.25
for x, expected in ((1, [2.25, -2.5, 0.75, 1]), (3, [2.25, -2.0, 0.75, 1])):
    p = [(x + 0.5) / 5, 0.5, 0.5, 1.0]
    actual = [sum(a * b for a, b in zip(row, p)) for row in metadata["unit_to_object"]]
    assert all(math.isclose(v, w, abs_tol=1e-12) for v, w in zip(actual, expected)), actual

for field, limit, expected in (
        ("temperature", 45, (0., .25, .625, 1., 0.)),
        ("flame", 63, (0., .5, 0., 0., .25, 1.5, 0.))):
    run = extract(field, limit)
    assert run.returncode == 0, run.stderr
    meta = json.loads(run.stdout)
    assert meta["shape_zyx"] == [3, 3, len(expected)]
    samples = struct.unpack(f"={limit}f", Path("samples.f32").read_bytes())
    assert samples[4 * len(expected):5 * len(expected)] == expected

run = extract("color", 45, "--rgb")
assert run.returncode == 0, run.stderr
samples = struct.unpack("=135f", Path("samples.f32").read_bytes())
assert samples[63:66] == (.25, .5, .75) and samples[69] == 1.
assert math.isclose(samples[70], .6, abs_tol=1e-6) and math.isclose(samples[71], .2, abs_tol=1e-6)
assert extract("density", 45, "--rgb").returncode != 0
for grid, limit in (("missing", 45), ("invalid", 45), ("distance", 45), ("density", 44), ("color", 45)):
    run = extract(grid, limit)
    assert run.returncode != 0 and run.stderr, (grid, run)
print("Verified scalar and RGB samples, halo, affine map, missing and invalid data and memory bound.")
