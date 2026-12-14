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
for mode, levels in (("FULL", 0), ("HALF", 65535), ("VARIABLE", 255)):
    # The first leaf spans [0,1]. VARIABLE uses the smallest bit width
    # satisfying NanoVDB's absolute tolerance .01 on every fog voxel.
    run = extract("thin", 99, "--precision", mode, "--clipping", "0.006")
    assert run.returncode == 0, run.stderr
    meta = json.loads(run.stdout)
    assert meta["active_xyz"] == [[1, 1, 1], [3, 2, 2]], meta
    samples = struct.unpack("=99f", Path("samples.f32").read_bytes())
    for i, source in enumerate((.4987, 1., .005, .001, .0005)):
        value = round(source * levels) / levels if levels else source
        assert math.isclose(samples[45+i], value, abs_tol=1e-7), (mode, i, samples[45+i], value)
    assert math.isclose(samples[53], .004, abs_tol=1e-7)
    run = extract("color", 45, "--rgb", "--precision", mode, "--clipping", "0.8")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["active_xyz"] == [[3, 1, 1], [4, 2, 2]]
    samples = struct.unpack("=135f", Path("samples.f32").read_bytes())
    assert samples[63:66] == (.25, .5, .75)
run = extract("thin", 99, "--clipping", "2.0")
assert run.returncode == 0 and json.loads(run.stdout)["active_xyz"] is None
for args in (("--precision", "low"), ("--clipping", "inf"), ("--clipping", "-.2"), ("--unknown",)):
    assert extract("density", 45, *args).returncode != 0
print("Verified full, half and variable leaf precision and clipping topology.")
for grid, limit in (("missing", 45), ("invalid", 45), ("distance", 45), ("density", 44), ("color", 45)):
    run = extract(grid, limit)
    assert run.returncode != 0 and run.stderr, (grid, run)
print("Verified scalar and RGB samples, halo, affine map, missing and invalid data and memory bound.")

# The default command retains its local crop. Describing a field ignores
# dense storage but preserves clipped topology in native half-open indices.
output = Path("samples.f32")
old_samples = output.read_bytes()
run = extract("off_topology", 1, "--describe")
assert run.returncode == 0, run.stderr
description = json.loads(run.stdout)
assert description["active_index_xyz"] == [[0, 3, 1], [1, 4, 2]]
center = [4, 3, 1, 1]
world = [sum(a * b for a, b in zip(row, center)) for row in description["index_to_object"]]
assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(world, (2.25, -1, .75, 1)))
color = extract("off_topology_color", 1, "--rgb", "--describe")
assert color.returncode == 0, color.stderr
color_description = json.loads(color.stdout)
color_center = [3, 3, 1, 1]
color_world = [sum(a * b for a, b in zip(row, color_center))
               for row in color_description["index_to_object"]]
assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(world, color_world))
assert output.read_bytes() == old_samples
assert extract("off_topology", 26).returncode != 0

# Read a shared 7 x 3 x 3 window even though x=4 lies past the legacy crop.
window = ("--window", "-1", "2", "0", "7", "3", "3")
for mode, levels in (("FULL", 0), ("HALF", 65535), ("VARIABLE", 65535)):
    # This VARIABLE leaf uses 16 bits for its lone active sample at the
    # endpoint. The mixed leaf above separately tests 8-bit selection.
    run = extract("off_topology", 63, *window, "--precision", mode, "--clipping", ".5")
    assert run.returncode == 0, run.stderr
    meta = json.loads(run.stdout)
    assert meta["active_xyz"] == [[1, 1, 1], [2, 2, 2]]
    samples = struct.unpack("=63f", output.read_bytes())
    expected = round(.375 * levels) / levels if levels else .375
    assert math.isclose(samples[33], expected, abs_tol=1e-7), (mode, samples[33], expected)
    assert samples[29] == 1.
assert extract("off_topology", 62, *window).returncode != 0
assert extract("off_topology", 63, *window, "--describe").returncode != 0
assert extract("off_topology", 63, "--window", "2147483647", "0", "0", "2", "1", "1").returncode != 0
print("Verified topology-only description and bounded sampling of off-topology values.")
