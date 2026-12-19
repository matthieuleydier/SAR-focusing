# SAR-focusing

Learning Synthetic Aperture Radar by writing a focusing processor from scratch:
**Sentinel-1 Level-0 raw data → Single Look Complex (SLC) image → amplitude and phase**.

The chain is meant to be **pedagogic and visual**: every stage keeps its
intermediate result and has a plot, so you can *see* what each step does.

![Every step of the Range-Doppler Algorithm on three simulated point targets](docs/img/01_pipeline.jpg)

## The pipeline

| # | Stage | What happens | Module | Status |
|---|-------|--------------|--------|--------|
| 0 | Level-0 decoding | Parse ISP packet headers, decode FDBAQ I/Q samples into a raw echo matrix, rebuild the chirp from the headers | `sarfocus/level0/` | ✅ |
| 0′ | Simulation | Synthetic raw echoes of point targets (known answer, for learning/testing) | `sarfocus/simulate.py` | ✅ |
| 1 | Range compression | Matched filter with the transmitted chirp: a 10 µs pulse becomes a ~5 m peak | `sarfocus/range_compression.py` | ✅ |
| 2 | Azimuth FFT | Go to the range-Doppler domain, where all targets at a given range share one migration curve | `sarfocus/focus.py` | ✅ |
| 3 | RCMC | Range cell migration correction: straighten the hyperbolas (sinc interpolation) | `sarfocus/rcmc.py` | ✅ |
| 4 | Azimuth compression | Matched filter on the Doppler phase history, then inverse FFT | `sarfocus/azimuth_compression.py` | ✅ |
| 5 | SLC products | Amplitude (dB), phase | `sarfocus/slc.py` | ✅ |
| — | Visualisation | Chirp, every pipeline step (amp + phase), impulse response vs. theory | `sarfocus/viz.py` | ✅ |
| 1–5 on real data | Stripmap focusing | Orbit → effective velocity, Doppler centroid, squinted RDA on the real echoes, HH/HV SLCs | `sarfocus/stripmap/` | ✅ (see below) |

Next steps: Doppler ambiguity estimation, secondary range compression, processing the
whole acquisition block by block, radiometric calibration, geocoding.

![Impulse response of a focused point target](docs/img/02_impulse_response.png)

## Getting started (local VS Code)

The project is managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml`
lists the dependencies and the committed `uv.lock` pins their exact versions,
so everyone (and every machine) gets the same environment.

1. Install uv once ([other methods](https://docs.astral.sh/uv/getting-started/installation/)):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh                                   # macOS / Linux
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows
   ```
2. Clone and create the environment (uv also downloads the Python version in `.python-version` if needed):
   ```bash
   git clone https://github.com/matthieuleydier/SAR-focusing.git
   cd SAR-focusing
   uv sync                      # creates .venv with the package + dev tools (pytest, ipykernel)
   uv sync --extra fast         # optional: also install numba
   ```
3. Run things through `uv run` (no need to activate the venv):
   ```bash
   uv run pytest                              # point-target + Level-0 decoder tests
   uv run python examples/01_point_targets.py # writes figures/*.png
   ```
4. Open the folder in VS Code: it uses `.venv` and the pytest config from `.vscode/settings.json`.

### Day-to-day maintenance

| Task | Command |
|------|---------|
| Add a dependency | `uv add xarray` (dev only: `uv add --dev ruff`) |
| Remove a dependency | `uv remove xarray` |
| Upgrade everything within the constraints | `uv lock --upgrade && uv sync` |
| Check the lock file matches `pyproject.toml` | `uv lock --check` |

Commit `pyproject.toml` and `uv.lock` together whenever they change.

## Real Sentinel-1 data

`scripts/fetch_s1_sm_l0.sh` searches the Copernicus Data Space catalogue for a
recent Stripmap Level-0 product and downloads it into `data/` (free CDSE account needed):

```bash
export CDSE_USER='you@example.com'
read -rs CDSE_PASS && export CDSE_PASS     # type your password (not echoed)
bash scripts/fetch_s1_sm_l0.sh              # newest product, or pass a product Id from the list
```

If your account uses two-factor authentication, also `export CDSE_TOTP=<6-digit code>`.
The script stops with the server's message if the login fails, instead of a bare 401.

`data/` and raw products (`*.SAFE`, `*.zip`, `*.dat`) are git-ignored: they are large.

### Decoding it (step 0)

```bash
uv sync --extra fast                                   # numba: the decoder runs ~100x faster
uv run python examples/02_decode_level0.py             # first .SAFE in data/, 4096 echoes from the middle
uv run python examples/02_decode_level0.py --pol hv --count 8000
uv run python examples/02_decode_level0.py --demo      # no product? encode + decode a synthetic one
```

It prints a summary of the product and writes one figure per sub-step:

| Figure | What you see |
|--------|--------------|
| `l0_1_headers.png` | Every packet header against time: noise/calibration pulses around the echoes, PRF, SWST, samples per echo, chirp, gain, missing packets |
| `l0_2_packet.png` | One packet opened up: byte layout (headers, IE/IO/QE/QO channels), the FDBAQ BRC and THIDX of each block, the decoded echo and its Gaussian I/Q statistics |
| `l0_3_fdbaq_maps.png` | BRC and THIDX of every block of every echo: the compression already "sees" the scene |
| `l0_4_raw.png` | The raw echo matrix (amplitude dB + phase): unfocused |
| `l0_5_spectra.png` | Range spectrum (chirp bandwidth inside fs), azimuth spectrum (antenna pattern, Doppler centroid), I/Q balance |
| `l0_6_replica.png` | The transmitted chirp rebuilt from TXPL / TXPRR / TXPSF |
| `l0_7_range_compressed.png` | First taste of focusing: range compression with that replica |

To check the decoder against an independent one ([sentinel1decoder](https://pypi.org/project/sentinel1decoder/)),
on synthetic packets and on the product in `data/`:

```bash
uv sync --extra fast --group crosscheck
uv run pytest tests/test_level0_crosscheck.py -v
```

The decoded echoes are saved to `data/raw_<pol>_<first>_<count>.npz`; load them
with `sarfocus.level0.RawEchoes.load(path)` (data matrix + headers + `RadarParams`).

In Python:

```python
from sarfocus.level0 import Level0Product
hh = Level0Product("data/S1C_S1_RAW__0SDH_....SAFE").open("hh")
print(hh.summary())
raw = hh.read_echoes(first=20000, count=4096)   # raw.data: (4096, n_range) complex64
```

## Focusing the real product (Range-Doppler Algorithm)

```bash
uv sync --extra fast                               # numba: the Level-0 decoder needs it on real data
uv run python examples/03_focus_stripmap.py        # first .SAFE in data/, HH and HV, 8192 echoes
uv run python examples/03_focus_stripmap.py --count 12000 --pols hh
uv run python examples/03_focus_stripmap.py --demo # small synthetic product, no download needed
```

The code is in `src/sarfocus/stripmap/`, one module per idea:

| Step | What happens | Module |
|------|--------------|--------|
| 1 | Orbit from the sub-commutated header words, then the effective velocity Vr(range) by placing targets on the WGS84 ellipsoid and fitting their range histories | `orbit.py` |
| 2 | Range compression with the replica rebuilt from the headers (Hamming taper) | `rda.py` |
| 3 | Doppler centroid per range block (ACCC), robust polynomial fit | `doppler.py` |
| 4 | Azimuth FFT: Doppler frequencies unwrapped around f_dc | `rda.py` |
| 5 | RCMC: 8-tap sinc interpolation to R0/D(f), with range-dependent Vr | `rda.py` |
| 6 | Azimuth matched filter exp(+j4πR0(D-1)/λ), Hamming window centred on f_dc, inverse FFT | `rda.py` |

Figures written to `figures/`:

| Figure | What you see |
|--------|--------------|
| `focus_1_orbit.png` | Ground track, altitude, orbit-fit residuals |
| `focus_2_geometry.png` | Satellite / ground / effective velocity, incidence angle, a target's range history vs the hyperbola |
| `focus_3_doppler.png` | Doppler centroid across the swath, azimuth spectra (antenna pattern) |
| `focus_4_pipeline.png` | Quicklooks of the five stages: raw, range compressed, range-Doppler, RCMC, SLC |
| `focus_5_target_journey.png` | The brightest scatterer followed through every stage at full resolution, with the predicted migration curve |
| `focus_6_impulse_response.png` | Range and azimuth cuts through a bright point, against the theoretical resolution |
| `focus_7_slc_<pol>.png` | The SLC amplitude on a ground-range grid, and a full-resolution phase crop |
| `focus_8_dual_pol.png` | HH, HV and a colour composite (R = HH, G = HV, B = HH/HV) |

The SLCs are saved as `data/slc_<pol>.npy` (complex64, only the fully focused rows), with `data/slc_meta.json`.
Memory: about two complex matrices of `count x range samples x 8 bytes` at once (8192 x 25000 is about 3.3 GB).

What is simplified for now: Doppler ambiguity assumed 0 (Sentinel-1 is yaw-steered), no secondary range
compression, one Vr per range for the whole block, no antenna pattern or radiometric calibration.
In the `--demo` scene the clutter is sparse, so the -60 dB range sidelobes of the bright points show up as
faint horizontal lines; on a real, dense scene they are hidden.

## Layout

```
src/sarfocus/      the package (one module per focusing step + viz)
examples/          runnable, step-by-step scripts
tests/             pytest checks on simulated point targets
scripts/           data download helpers
data/              your local L0 products (not in git)
figures/           generated plots (not in git)
docs/img/          figures shown in this README
```
