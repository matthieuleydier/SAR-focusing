# SAR-focusing

Learning Synthetic Aperture Radar by writing a focusing processor from scratch:
**Sentinel-1 Level-0 raw data → Single Look Complex (SLC) image → amplitude and phase**.

The chain is meant to be **pedagogic and visual**: every stage keeps its
intermediate result and has a plot, so you can *see* what each step does.

![Every step of the Range-Doppler Algorithm on three simulated point targets](docs/img/01_pipeline.jpg)

## The pipeline

| # | Stage | What happens | Module | Status |
|---|-------|--------------|--------|--------|
| 0 | Level-0 decoding | Parse ISP packet headers, decode FDBAQ I/Q samples into a raw echo matrix | `sarfocus/level0/` | planned |
| 0′ | Simulation | Synthetic raw echoes of point targets (known answer, for learning/testing) | `sarfocus/simulate.py` | ✅ |
| 1 | Range compression | Matched filter with the transmitted chirp: a 10 µs pulse becomes a ~5 m peak | `sarfocus/range_compression.py` | ✅ |
| 2 | Azimuth FFT | Go to the range-Doppler domain, where all targets at a given range share one migration curve | `sarfocus/focus.py` | ✅ |
| 3 | RCMC | Range cell migration correction: straighten the hyperbolas (sinc interpolation) | `sarfocus/rcmc.py` | ✅ |
| 4 | Azimuth compression | Matched filter on the Doppler phase history, then inverse FFT | `sarfocus/azimuth_compression.py` | ✅ |
| 5 | SLC products | Amplitude (dB), phase | `sarfocus/slc.py` | ✅ |
| — | Visualisation | Chirp, every pipeline step (amp + phase), impulse response vs. theory | `sarfocus/viz.py` | ✅ |

Next steps on real data: Doppler centroid estimation, secondary range compression,
using the real orbit/velocity, then the Level-0 reader.

![Impulse response of a focused point target](docs/img/02_impulse_response.png)

## Getting started (local VS Code)

```bash
git clone https://github.com/matthieuleydier/SAR-focusing.git
cd SAR-focusing
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # add ",fast" to also install numba
pytest                             # 4 point-target tests
python examples/01_point_targets.py   # writes figures/*.png
```

Open the folder in VS Code: it picks up `.venv` and the pytest config from `.vscode/settings.json`.

## Real Sentinel-1 data

`scripts/fetch_s1_sm_l0.sh` searches the Copernicus Data Space catalogue for a
recent Stripmap Level-0 product and downloads it into `data/` (free CDSE account needed):

```bash
CDSE_USER=you@example.com CDSE_PASS='...' ./scripts/fetch_s1_sm_l0.sh
```

`data/` and raw products (`*.SAFE`, `*.zip`, `*.dat`) are git-ignored: they are large.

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
