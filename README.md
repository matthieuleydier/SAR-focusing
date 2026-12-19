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
| — | Level-0 visualisation | Packet headers along the take, FDBAQ block codes, raw echoes and spectra, first range compression | `sarfocus/viz_level0.py` | ✅ |

Next steps on real data: Doppler centroid estimation, secondary range compression,
using the real orbit/velocity, then the Level-0 reader.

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
   uv sync                      # creates .venv with the package (incl. numba) + dev tools (pytest, ipykernel)
   ```
3. Run things through `uv run` (no need to activate the venv):
   ```bash
   uv run pytest                              # point-target and Level-0 decoder tests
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

### First look at the Level-0 product

```bash
uv run python examples/02_level0_first_look.py            # first .SAFE in data/
uv run python examples/02_level0_first_look.py data/S1C_...SAFE --n-echoes 6000 --start 0.3
```

It prints a summary of each polarisation (packets, swath, PRF, chirp, sampling) and writes:

| Figure | What you see |
|--------|--------------|
| `level0_1_packet_timeline.png` | Header fields packet by packet: calibration/noise pulses at the start and end, PRF, SWST, gain |
| `level0_2_fdbaq_blocks_<pol>.png` | The on-board compression: bit rate code and gain of every 128-sample block |
| `level0_3_raw_echoes_<pol>.png` | Decoded raw echoes, I/Q histogram, range spectrum (chirp bandwidth), Doppler spectrum |
| `level0_4_chirp_replica.png` | The transmitted chirp rebuilt from the header fields TXPSF, TXPRR, TXPL |
| `level0_5_range_compressed_<pol>.png` | Raw echoes next to the same echoes after range compression |

The decoded block is saved as `data/<product>_<pol>_block.npz` for the next focusing steps.

To check the decoder against an independent one ([sentinel1decoder](https://github.com/Rich-Hall/sentinel1decoder)) on your product:

```bash
uv sync --group crosscheck
uv run pytest tests/test_level0_crosscheck.py -v
```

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
