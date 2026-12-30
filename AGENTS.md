# AGENTS.md

Context for any AI assistant (or person) starting to work on this repository.
The [README](README.md) says how to *use* sarfocus; this file says why it is the way it is, how to
change it, and what is proven or not. State of the project: **2026-12-30** (ships: land mask, positions, IW).

## The goal

The owner, Matthieu, is learning Synthetic Aperture Radar by writing a focusing processor from scratch:
Sentinel-1 **Level-0 raw data → SLC image → amplitude and phase**, then what can be done with it.

Understanding comes before performance:

- **Pedagogic and very visual.** Show every step of the processing in a smart way: a new step comes with
  a figure that answers one question ("where does this pixel go?"), not only with a result.
- **Explain the physics in the docstring** of the module: what goes wrong without this step, the formula, the units,
  orders of magnitude ("1000 m of relief = 350 pixels").
- **Write the algorithm ourselves.** Don't replace a step with a ready-made SAR library (SNAP, ISCE...). Independent tools
  are welcome as a *check*, like `sentinel1decoder` for the decoder and ESA's SLC for the focusing.
- **Be honest about what is simplified, guessed or unverified**, in the code and in the README.

Matthieu mostly writes in French: answer in French. Code, docstrings, figures, README and pull requests are in English.

## Commands

```bash
uv sync --extra fast                       # environment; `fast` = numba, needed by the end-to-end tests
uv run sarfocus demo --mode sm             # whole chain on a synthetic product (also iw, ew, wv)
uv run sarfocus map --demo                 # geocoding on a simulated island (downloads terrain tiles)
uv run sarfocus ifg --demo                 # interferogram of two simulated passes over Ischia (--mode iw: Briancon)
uv run sarfocus ships --demo               # ships on a simulated sea (CFAR); --demo coast: around Ischia, with land (downloads terrain tiles)
uv run sarfocus compare --demo             # comparison with ESA, on a synthetic pair
uv run sarfocus <command> --help

uv run pytest tests/test_stripmap.py       # one file: do this while working
uv run pytest                              # everything: about 4-5 minutes on 4 cores
```

- Eight test files take 45 s or more each (`test_coast`, `test_modes`, `test_aoi_focus`, `test_validate`, `test_mapping`, `test_interferogram`, `test_ifg_iw`, `test_atmosphere`); the other ten take
  under 30 s each. Several files can run at the same time in separate processes.
- `test_level0_crosscheck.py` is skipped unless you add its group: `uv sync --extra fast --group crosscheck`.
- There is no CI and no linter configured: running the tests before a pull request is up to you.

## Where things are

The README has the [full layout](README.md#layout). To find your way:

- `pipeline.py` is the backbone: `decode_product`, `focus_product`, `map_product`. The command line (`cli.py`), the web page
  (`app/`) and the examples all call it, so put the logic there or below, never in the interface.
- There are **two Range-Doppler Algorithms, on purpose**. `focus.py`, `simulate.py`, `range_compression.py`, `rcmc.py`,
  `azimuth_compression.py` are the short textbook version on simulated points. `stripmap/` is the one for real data
  (squint, varying velocity, big matrices). Don't merge them.
- IW and EW go through `tops/`, WV through `wave.py`; `focus_product` chooses from the packet headers.
- Computation and figures are separate: `*viz.py` files only draw.
- `features/strips.py` cuts an image into bursts for the interferograms (one strip in Stripmap). Any resampling of an IW or EW image must go
  through it: the Doppler runs with time and has to be removed first.
- `features/` is what we do with `SLC` objects: interferograms, coherence and ships today, calibration and segmentation later.

## Decisions already made

| Decision | Why |
|---|---|
| Simulate first, then real data | The answer is known exactly, so an error is visible |
| Stripmap (SM) before the other modes | One fixed beam: the simplest to focus |
| Range-Doppler Algorithm | Each step has a clear picture |
| `uv` only: `pyproject.toml` + committed `uv.lock` | Easy to maintain. Use `uv add`; no `requirements.txt`, no `pip install` instructions |
| Few dependencies: numpy, scipy, matplotlib, pillow; numba optional | The code stays readable; a numba loop must also run without numba, only slower |
| Network and web page with the standard library only | `sarfocus app` is a local server on 127.0.0.1, one HTML page and Leaflet |
| Focus only the searched area + 5 %, at full resolution | Faster, and no pixel is averaged away. Averaging is for the figures only |
| Range shift fixed with ESA's measured delay, not a fitted number | Don't tune a constant to make one product look right: find the physical cause |
| Two pixel sizes on the map | The whole map must fit in memory (`choose_grid`); the finer web tiles are read piece by piece in the SLC (`detail_zoom`, `read_detail`) |
| Interferograms computed in radar geometry, then put on the map | the map grid is the same for all dates |
| Interferograms have their own screen in the app | The map must not be overloaded (asked by the owner). One step at a time, one interferogram at most on the map |
| App: figures in one line under the map, one shown large on demand; panels fold | Scrolling through a gallery was not practical (asked by the owner). Don't put figures back in the side panel |
| App: the page keeps nothing, `outputs/` does | Closing the window must not cost a focusing: `/api/state` lists the images already made and the running jobs |
| Air: only the part that follows the altitude, on one pair | Chosen by the owner before a weather model or a stack of 15-20 images. The step 4 image stays available: a movement can look the same |
| Air: neighbours are compared, the phase is never unwrapped along the line | One line through the whole image failed on the first real pair: turbulence over several turns, and an "explained variance" that was high by construction |
| Ships: ratio to the sea around (CFAR), no calibration first | A ratio does not depend on the unit. Speckle x waves (K distribution): speckle alone gives ~40 times too many false alarms |
| Ships: land masked in radar geometry, with its height | A cliff is drawn over the sea, towards the radar: the coastline of a map would leave it unmasked |
| Ships in IW: average columns, never lines | The Doppler runs with time inside a burst; the correlation between two lines would need a deramp, between two columns not |
| IW, EW: the mean of each burst is removed from the raw data, not in Stripmap | The rotating beam meets this constant ~3 times per burst: bands. A fixed beam makes no bands, and the validated Stripmap result is left as it is |
| Known fringes (sea, relief) removed *before* averaging | Otherwise steep slopes look incoherent. `raw()` and `flattened()` put them back |

## Conventions that are easy to break

- **Arrays**: `(n_azimuth, n_range)`, `complex64`. Rows = pulses (time), columns = slant range, near range first.
- **Phase**: a target at range R0 keeps `exp(-j 4π R0 / λ)`, as in ESA's products. Interferograms depend on it. A constant
  -π/4 from the azimuth FFT is left in; it cancels between two of our images.
- **Interferogram**: `s1 * conj(s2)`, first date first, so phase = `4π/λ (R2 - R1)`; ground coming closer = negative phase. `Bn > 0` = second satellite
  above the line of sight of the first; the phase then *decreases* with height.
- **Air**: dN = N(second date) - N(first date), in millionths; more N on the second date = positive phase, and a phase that *decreases* with altitude.
- **IW / EW images**: `SLC.extra` keeps the lines a burst shares with its neighbours (not shown in `data`), and `meta["bursts"]` its Doppler. The
  alignment along the track must be good to ~1/1000 line (`align_bursts`). A cropped SLC loses its bursts.
- **Doppler**: frequencies are unwrapped around the centroid, `[fdc - PRF/2, fdc + PRF/2)`. The ambiguity is assumed to be 0.
- **Range**: `INTERNAL_DELAY_S` (`level0/constants.py`), the time spent inside the instrument (~65 m), is removed.
  `DELTA_T_SUPPL` is another delay, and it stays.
- **Azimuth time**: row times in an `SLC` are *packet* times. The true zero-Doppler time is
  `packet time + τ/2 - rank × PRI` (~17 m along track). Only `mapping.py` applies it; `aoi_window` and `geolocation_grid` in
  `geocode.py` don't. ESA dates its lines τ_mid/2 earlier than ours (~19 m): this is a convention, not an error.
- **Heights**: terrain tiles are above the *geoid*, the orbit is relative to the *ellipsoid* (~50 m apart in France). Use
  `catalog/geoid.py` when the position matters.
- **Coordinates**: a point typed by the user is `lat,lon`; a box and everything inside the code is `lon, lat`.
- **`SLC.meta` travels with the image** (`slc.py`): add what later steps need there, and keep older `.npz` files readable.
- **Memory**: a Stripmap block is about 8000 x 25000 samples. Work in chunks and in single precision, as `stripmap/rda.py` does.
- **Figures**: amplitude in grey dB, phase in `jet` (`colors.py`, asked by the owner: don't change it; its red-to-blue line at ±π is a wrap, not a cliff), titles that say what to look at. Names follow the step
  (`l0_*`, `focus_*`, `map_*`, `ifg_*`, `ships_*`, `compare_*`); `--no-plots` must keep working.

## What is proven, and what is not

| Part | Status |
|---|---|
| Stripmap focusing, HH | **Validated** on one real Sentinel-1C product (S1, 2026-12-19) against ESA's SLC: coherence 0.906 out of 0.913 possible, orbit within 1.6 m, azimuth within 0.2 m |
| Range position | -2.34 m remains on that product, unexplained. ESA's "SWST bias" is a suspect, not verified. Don't fit it away |
| HV and other Stripmap products | Not compared with ESA |
| IW, EW, WV | Tested on simulated echoes only; no real result has been compared with ESA's. `compare` handles Stripmap only |
| IW: bands on the sea | On a real S1D image (Gibraltar, 2026-11-01), 3 faint bright bands per burst cycle. The raw data hold a constant (VH: 0.27 count, 5 to 9 % of the echoes), which makes the same bands in a simulation. It is now removed (`remove_offset`). **Not confirmed yet on the refocused image** |
| Image on the map | Tested on simulated images. **Not confirmed on a real product yet**: look at the "position check" line in the log and at `map_5_check.png` |
| Interferograms | Tested on simulated pairs, one of them from raw data through our focusing: the tests accept 0.15 rad of mean error at most, 0.35 rad of spread. **No real pair yet** |
| Interferograms, IW | Tested on simulated pairs: drawn over Briancon, and 3 short IW1 bursts from raw data through our focusing (0.02 rad of slow error at full coherence). One real pair ran on 2026-12-26 (Briancon, S1A 2023-07-20 / 08-01, VV IW1): coherence 0.48, seam corrected to 0.02 rad; not compared with another processor. EW: same code, never tested |
| Air, phase against altitude | Simulated air: the profile of refractive index comes back within its uncertainty (bootstrap x 2, factor from simulations). The real Briancon pair gives a clear trend; not confirmed by a weather model. A rising summit imitates it (`clear` is a rule of thumb) |
| Ships | Tested on simulated images only. The waves follow the law the detector supposes: the false alarm rate is right within a factor ~2. Land mask and positions: tested on an island. IW: five ships from simulated raw echoes through our focusing, within 12 m; sub-swaths merged; ghosts flagged from the formula. First real image on 2026-12-30 (Strait of Hormuz, IW VH, 2023-01-31): 739 detections, not checked; the brightest ships were missing, most likely thrown away as "too long" (side lobes; reproduced in simulation, `SIZE_DB`). Look at `ships_4_tail.png` (does the law fit the sea?). EW never tested |
| Instrument delay | From ESA's annotations for S1A, S1B, S1C; a guess for S1D |

Known simplifications: no secondary range compression, no antenna pattern or radiometric calibration, one velocity
profile per block, no correction of the atmosphere in the position (~5 m on the ground).

After a change to the focusing, simulated tests are not enough: ask the owner to run `sarfocus compare` on the real product and compare
with the numbers above.

## Working on the repository

- Work on a **new branch** from an up-to-date `main` and open a pull request. Don't commit to `main`.
- Add a test with a **known answer** (a simulated target, a brute-force computation), not only "it runs". Tests never use the network.
- Update the README when a command, an output or a limit changes, and this file when a decision, a convention or a status changes.
- Never commit SAR products or results: `data/` and `outputs/` are git-ignored, and one product is 1 to 2 GB. Figures shown in the
  README go in `docs/img/`.
- Never write Copernicus credentials in a file of the repository, a command line or a log.
- The real products are on the owner's computer. A cloud assistant may not reach Copernicus: use the demos, then give the exact command to run
  and say which log line or figure to send back.
- If `uv` complains about a "missing RECORD" or `No module named sarfocus`, the `.venv` is broken: see the README's
  [troubleshooting](README.md#troubleshooting). If it keeps coming back, put the environment outside the repository
  (`UV_PROJECT_ENVIRONMENT`); a folder synchronised by a cloud service is the suspected cause.

## What comes next

1. Confirm the image on the map with the real product.
2. Amplitude: calibration, speckle reduction, HH/HV colours, changes between two dates.
3. Interferograms: the simulated pairs work (SM, IW); next, a real IW pair over Briancon (the owner has the images), then the rest of the atmosphere (weather model, or a stack), phase unwrapping and merging the
   IW sub-swaths.
4. Ships (the owner's goal since 2026-12-29): simulated sea, land mask and positions done; IW from simulated echoes done; next: a real IW scene over the Strait of Hormuz (asked by the owner), then a check with AIS.
5. Segmentation (water, city, vegetation) from amplitude and coherence.

This order is a proposal, not a decision: ask before starting a new step. Validating IW against ESA is also open.
