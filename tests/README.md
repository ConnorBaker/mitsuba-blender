# Test suite

The tests run with pytest **inside headless Blender**, since they exercise
`bpy` and the addon itself. `tests/run.py` is a plain host-side Python script
that launches Blender, runs pytest in it, and propagates the result.

## Requirements

- Set the `BLENDER` environment variable to a Blender 4.2+ executable:

  ```sh
  export BLENDER=/path/to/blender-4.2.22-linux-x64/blender
  ```

- Blender's bundled Python must have `mitsuba` and `pytest` installed:

  ```sh
  /path/to/blender-4.2.22-linux-x64/4.2/python/bin/python3.11 -m pip install mitsuba==3.9.0 pytest
  ```

- To run the suite against a local Mitsuba build instead of the wheel, point
  `MITSUBA_PYTHON` at a directory containing the `mitsuba` and `drjit`
  packages (compiled for Blender's Python version):

  ```sh
  export MITSUBA_PYTHON=/path/to/mitsuba3/build/python
  ```

## Running

```sh
python3 tests/run.py                     # all fast tests (unit/roundtrip/golden)
python3 tests/run.py tests/unit/test_smoke.py       # one file
python3 tests/run.py tests/unit/test_smoke.py -k engine -v   # any pytest args
python3 tests/run.py --all               # include slow and packaging tests
python3 tests/run.py -m packaging        # only packaging tests
```

Golden render tests compare against small EXR references committed under
`tests/golden/refs`. After an intentional change in rendering output,
regenerate them with:

```sh
python3 tests/run.py tests/golden --update-refs
```

All arguments except `--all` are forwarded to pytest verbatim. The launcher
prints the tail of the pytest report plus a final `PASS`/`FAIL` line; the full
(noisy) Blender output is written to a log file whose path is printed at the
end. The exit code is pytest's exit code (non-zero on failure, also when
Blender crashes before pytest can report).


## Nested absorption CUDA acceptance

Set `R` to the HSR review workspace, which owns the Nix Blender and Mitsuba
outputs and the shared GPU lock. The runner defaults to the verified nested
absorption replay checkout and its saved Cycles OptiX baseline. Override
`NESTED_REPLAY` and `NESTED_CYCLES_BASELINE` to point to equivalent inputs.

```sh
R=/path/to/hsr-review bash tests/run_nested_absorption_cuda --preflight
R=/path/to/hsr-review bash tests/run_nested_absorption_cuda --queue
```

The preflight loads the packed export and checks the signed camera rays.
The queued run compares six independent 8,192-spp Mitsuba CUDA draws per
case against the saved OptiX draws and Beer–Lambert oracle. It covers camera
starts outside and inside both boxes with world absorption or vacuum.
The control changes only the child's medium interfaces. Outputs and
input SHA-256 receipts go under `$R/results/volume-nested-export-cuda`.
The [verified CUDA receipt](res/nested_absorption_cuda_receipt.json) records
the matched and deliberately incorrect binding errors.

## Nested isotropic scattering CUDA acceptance

The same packed-box path has a separate opt-in
`use_nested_isotropic_scattering=True`. It requires exact common isotropy
and Cycles volume bounces set to zero. This preserves first-event direct
volume lighting. The source-only replay starts with the verified HSR
single-scatter scene and its saved OptiX baseline.

```sh
R=/path/to/hsr-review bash tests/run_nested_scatter_export_cuda --preflight
R=/path/to/hsr-review bash tests/run_nested_scatter_export_cuda --queue
```

Set `NESTED_SCATTER_REPLAY` and `NESTED_CYCLES_BASELINE` to equivalent
review inputs if needed. The launcher checks packed interfaces, RGB
coefficients, camera rays, point-light intensity and the bounce budget
before rendering. The same scorer evaluates both the direct-integrator
and packed-export comparisons. The [verified packed receipt](res/nested_scatter_export_cuda_receipt.json) also compares the two
Mitsuba paths with identical seeds.

## Markers

- `@pytest.mark.slow`: takes more than a few seconds (e.g. golden renders at
  higher spp). Skipped by default, included with `--all` or an explicit `-m`.
- `@pytest.mark.packaging`: builds the extension zip and installs it into a
  factory Blender. Slow; same opt-in rules.

CI runs the full set (`--all`).

## Layout

- `run.py`: host-side launcher (see above).
- `_bootstrap.py`: runs inside Blender; invokes `pytest.main()` and reports
  the exit code back to `run.py`.
- `conftest.py`: shared fixtures:
  - `mi_addon` (session): symlinks the in-repo extension into Blender's
    `user_default` extension repository and enables it.
  - `fresh_scene`: resets Blender to the factory startup scene.
  - `render_dict`: renders a Mitsuba scene dict, returns a numpy array.
  - `compare_images`: mean/RMSE image comparison with tolerances.
- `ztest.py`: statistical z-test comparison of two rendered scenes, used by
  the full-scene round-trip test.
- `unit/`, `roundtrip/`, `golden/`: test directories discovered by default.
