"""Exercise the actual OpenVDB library, including affine sample locations."""
import json
import math
import struct
import subprocess
from pathlib import Path

subprocess.run(["./fixture", "test.vdb"], check=True)


def extract(grid, limit=45):
    return subprocess.run(
        ["./mi-vdb-density", "test.vdb", grid, "samples.f32", str(limit)],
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

for grid, limit in (("missing", 45), ("invalid", 45), ("distance", 45), ("density", 44)):
    run = extract(grid, limit)
    assert run.returncode != 0 and run.stderr, (grid, run)
print("Verified density samples, halo, affine map, missing and invalid data and memory bound.")
