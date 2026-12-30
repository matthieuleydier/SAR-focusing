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
| 10 | On the map | Each pixel of the map is looked up in the radar image, with the orbit and the terrain: north up, over OpenStreetMap | `sarfocus/mapping.py` | ✅ ([below](#putting-the-image-on-the-map)) |
| 11 | Interferogram | Two dates, one difference of phases: relief, then movement of the ground, with Bn and Bt (SM, IW, EW) | `sarfocus/features/` | ✅ simulated pairs only so far ([below](#two-dates-the-interferogram)) |
| 12 | Ships | What is too bright to be the sea around it (CFAR) | `sarfocus/features/ships.py`, `coast.py` | ✅ simulated images, first real one being checked ([below](#finding-ships)) |
| — | Visualisation | Chirp, every pipeline step (amp + phase), impulse response vs. theory | `sarfocus/viz.py` | ✅ |
| 1–5 on real data | Stripmap focusing | Orbit → effective velocity, Doppler centroid, squinted RDA on the real echoes, HH/HV SLCs | `sarfocus/stripmap/` | ✅ ([below](#focusing-the-real-product-range-doppler-algorithm)) |
| 1–9 | IW and EW focusing (TOPS) | The beam rotates: unfold the Doppler, focus each burst, stitch bursts and sub-swaths | `sarfocus/tops/` | ✅ ([below](#the-other-modes-iw-ew-and-wv)), simulated data only so far |
| 1–6 | WV focusing | Each vignette is a small Stripmap image, plus its swell spectrum | `sarfocus/wave.py` | ✅ simulated data only so far |

Next steps: Doppler ambiguity estimation, secondary range compression, radiometric
calibration, phase unwrapping.

![Impulse response of a focused point target](docs/img/02_impulse_response.png)

## Quick start: from "where and when" to an SLC

Everything goes through one command, `sarfocus` (installed by `uv sync`, see below):

```bash
uv sync --extra fast                          # once: environment + numba (decoder ~100x faster)
uv run sarfocus demo                          # whole chain on a synthetic product, no download
uv run sarfocus demo --mode iw                # same for another mode: sm, iw, ew or wv

# 1. WHERE and WHEN: what did Sentinel-1 acquire over my area?
uv run sarfocus search "Toulouse" --start 2025-01-01 --end 2025-06-30 --open
# 2. pick one (the number in the first column) and download it (free CDSE account)
uv run sarfocus download 3
# 3. look, decode, focus
uv run sarfocus info                          # acquisition time, orbit, footprint, echoes
uv run sarfocus decode                        # step 0 with its 7 figures
uv run sarfocus focus --pols hh,hv            # focus your area (+5 %), one figure per step -> SLCs + full resolution pictures
uv run sarfocus map --open                      # the image on the map, north up (done by focus too)
uv run sarfocus compare --download             # is it right? our Stripmap SLC against ESA's
uv run sarfocus ifg --demo --open              # two dates: an interferogram, on a simulated pair
uv run sarfocus ships --demo                   # find ships on a simulated sea, step by step
uv run sarfocus ships --open                   # the ships of your focused image, on a map
uv run sarfocus show outputs/<product>/slc_hh.npz   # IW / EW / WV: one file per beam, slc_vv_iw1.npz...
```

`uv run sarfocus <command> --help` lists every option. Add `--no-plots` to `decode` /
`focus` when you only want the result, `-q` for less output, `-v` for more.

### Interactive mode: `sarfocus app`

```bash
uv run sarfocus app          # opens http://127.0.0.1:8765 in your browser, Ctrl+C to stop
```

A page with the controls on the left, the map in the middle, the results on the right, and the figures in one line under the map:

- **Panels**: the small tab on the edge of a panel folds or opens it, its border can be dragged (double-click: usual width). The left panel is
  only useful at the start: it folds by itself when an image opens, until you fold or open it yourself; then the app keeps your choice.
- **Figures**: click one to see it large over the map, click it again (or *Esc*) to go back. ← → go to the next one, a click on the large figure
  shows its real pixels, and the buttons above the line keep one step only (raw echoes, focusing, map, ships).
- **Full screen**: the button at the bottom right, or the *F* key. The panels come back when you leave.
- **Nothing to compute again**: *My focused images* lists everything already in `outputs/`, even if it is not in the current search. One click brings
  back the figures, the image on the map and the ships. The last image opens with the page. If you close the page during a focusing, it goes on
  and the page finds it again, as long as `sarfocus app` still runs in the terminal; stopping the terminal stops the job.

1. **Where**: type a place and press *Enter* or *Find* (other places with the same name are listed
   below the box, click one to switch), or *Draw a box* (click and drag on the map), or
   *Click a point* (with a radius in km).
2. **When**: two dates, or a quick window (last month, 6 months, 1 year, 3 years, all).
3. **What**: mode (Stripmap by default), level, pass, relative orbit, satellite, minimum share of the area covered.
   A card shows how the chosen mode scans the ground (animated) and how it is focused, and
   **Try it on a synthetic product** runs the whole chain in that mode without any download.
4. **Search**: the footprints appear on the map, a timeline (one row per relative orbit, dot size =
   share of your area covered) and a table. Click a row, a dot or a footprint to select it.
   Only one footprint per track is lightly filled, so the map and your area stay readable even
   with hundreds of acquisitions; the selected one stands out and the others fade.
   Tick several rows (or the box in the header for all) and use **Download selected** /
   **Focus selected**: they run one after the other, in one job. **New search** clears the area,
   the results and the selection.
5. **Download** (asks for your CDSE login once if it is not in the environment / `~/.netrc`;
   kept in memory only), then **Focus**: progress bar, the step-by-step log, and every figure of
   the focusing in the line under the map, with a caption. **Only my area** (ticked) focuses the area drawn on the
   map plus a buffer, and the image opens in a viewer where you can zoom down to the single pixel.
   Without it, the options follow the mode: number of echoes in
   Stripmap, sub-swaths and bursts in IW / EW, vignettes in WV. Under the buttons, a line says
   why Focus is not available (not downloaded yet, not a Level-0 product, a focusing already
   running), and errors pop up at the top of the page.

If the connection drops, searches and downloads are tried again by themselves (a download waits up
to about 80 seconds in all). If that is not enough, what was received is kept: press **Download**
again and it asks Copernicus for the missing part only (if the server can't do that, it starts over).

6. **On the map**: once focused, the image appears on the map, the right way round. A box on the map sets the
   opacity, switches between polarisations, shows what the relief hides, or the same image *without* the
   relief correction. Images of several dates can be on the map together. For an image focused before
   this existed, the **On the map** button does it (no need to focus again).

7. **Find ships**: once focused, this button masks the land and draws the [ships](#finding-ships) on the map; click a circle for its picture.
   Once done, the same button only shows them again; ↻ next to it searches again.

8. **Interferograms** have [their own screen](#two-dates-the-interferogram) (button at the top left), so the map stays readable.

The page talks to a small server on your own computer only (127.0.0.1); it uses the same
functions as the commands below, and the same `data/` and `outputs/` folders, so you can mix both.
The last search and the last image are restored when you reopen the page.

### Choosing the area: `sarfocus search WHERE`

`WHERE` is one string, the type is guessed:

| You type | Means |
|----------|-------|
| `"Toulouse"`, `"Etna"`, `"Svalbard"` | a place name, looked up on OpenStreetMap (its bounding box) |
| `43.60,1.44` | a point, **latitude,longitude** (the order Google Maps copies) |
| `43.60,1.44,20km` | a circle of 20 km around the point |
| `1.2,43.4,1.7,43.8` | a box **west,south,east,north** |
| `"POLYGON((1 43, 2 43, 2 44, 1 44, 1 43))"` | WKT, lon/lat |
| `my_area.geojson` | the first polygon of a GeoJSON file (draw one on [geojson.io](https://geojson.io)) |

### Choosing the dates and the product

| Option | Default | |
|--------|---------|---|
| `--start`, `--end` | `-1y`, `today` | `YYYY-MM-DD` (end included), or relative: `-30d`, `-6m`, `-2y` (`--start -3y` works as is) |
| `--mode` | `sm` | `sm` Stripmap, `iw`, `ew`, `wv`, `any`: sarfocus focuses the Level-0 of all of them |
| `--level` | `raw` | `raw` (Level-0), `slc`, `grd`, `ocn`, `any` |
| `--orbit` | | `asc` or `desc` |
| `--relorbit` | | relative orbit: the same viewing geometry comes back every 12 days per satellite, which is what interferometry needs |
| `--platform` | | `S1A`, `S1C`, `S1A,S1C`... |
| `--pol` | | `DH` (HH+HV), `DV` (VV+VH), `SH`, `SV` |
| `--min-coverage` | 0 | keep only products covering this % of your area |
| `--pick` | | ask right away which products to download |

The search prints a numbered table (✓ = sarfocus can focus it, ● = already downloaded),
saves it in `data/search.json` (`sarfocus list` shows it again), and draws:

| Output (`outputs/search/`) | What you see |
|--------|--------------|
| `search_map.html` | Interactive OpenStreetMap: your area in red, every footprint (blue ascending, orange descending), a clickable table; `--open` opens it |
| `search_timeline.png` | Every acquisition on a time axis, one row per relative orbit, dot size = share of your area covered, number = what to pass to `download`; acquisitions per month below |
| `search_footprints.png` | The same footprints as a static plot |

**Stripmap is rare.** Sentinel-1 acquires IW over almost all land; Stripmap only over some
islands, emergency areas and a few special targets. If a search finds nothing, widen it
(`--start -3y`, a bigger area) or use `--mode iw`: there is an image every few days almost everywhere.

### Downloading: `sarfocus download N [N ...]`

`N` is a number from the last search (or a product name / Id). Searching needs no account,
downloading needs a free [Copernicus Data Space](https://dataspace.copernicus.eu) one. The
credentials are taken, in this order, from:

1. `CDSE_USER` / `CDSE_PASS` (and `CDSE_TOTP` for two-factor accounts),
2. `~/.netrc`: `machine identity.dataspace.copernicus.eu login you@example.com password ...`
   (`chmod 600 ~/.netrc`), the "set it once" option,
3. a prompt (the password is not echoed).

It checks the free disk space, shows a progress bar, unzips into `data/` and deletes the zip
(`--keep-zip` to keep it). Products already in `data/` are skipped. A Stripmap Level-0 product
is 1-2 GB zipped. (`scripts/fetch_s1_sm_l0.sh` still works, but `sarfocus` does the same and more.)

### Focusing only your area, at full resolution

```bash
uv run sarfocus focus 3                                  # product #3 of the last search: the area you searched, + 5 %
uv run sarfocus focus --aoi "43.60,1.44,10km" --buffer 10   # another area, another buffer
uv run sarfocus focus --aoi none                         # no area: a block in the middle of the acquisition
```

A radar image has no longitude or latitude: its axes are the *azimuth time* (when the satellite passed
beside the target, at zero Doppler) and the *slant range* (how far it was). So the area is first
**SAR-coded**: each of its points is placed in the radar image with the orbit and the height of the
ground. Then only the echoes, bursts and range samples it needs are focused.

![SAR-coding an area: on the map, zero Doppler, in the radar image](docs/img/06_sar_coding.png)

![The area in the focused image, and a zoom at full resolution](docs/img/07_aoi_image.jpg)

| Output | |
|--------|---|
| `slc_<pol>.npz` | the complex image, never averaged, with the outline of the area and a grid of longitudes / latitudes |
| `fullres/slc_<pol>.png` | its amplitude, **one pixel = one sample** |
| `fullres/slc_<pol>.html` | the same in a browser page to zoom in, with the outline and the position under the mouse |
| `figures/focus_0_aoi.png`, `focus_9_aoi_<pol>.png` | the two figures above |

- The image stays in radar geometry: your rectangle looks rotated, and mirrored compared to a map (first
  line on top, near range on the left). The numbers of the corners are the same in every figure.
- **Height matters**: 1000 m of relief move a point by ~800 m towards the radar. The heights come from public
  terrain tiles (AWS; only tile numbers are sent); `--height 150` sets one height and downloads nothing.
- The log compares the orbit with the footprint of the manifest ("orbit check"): a few km is normal,
  more than 50 km means that the position of the area should not be trusted.
- Long areas are focused in blocks, about 3 GB of memory at most plus the image itself.

The code: `geocode.py` (map -> radar), `catalog/terrain.py` (heights), `fullres.py` (pictures).

### Putting the image on the map

```bash
uv run sarfocus map --open            # the last image focused (`focus` does it by itself, --no-map to skip it)
uv run sarfocus map 3 --zoom 12       # product #3 of the last search, lighter: nothing finer than zoom 12 (~27 m in France)
uv run sarfocus map --demo --open     # no product? an image of Ischia (Italy), simulated from its real terrain
```

A radar image looks rotated and mirrored on a map, and its mountains lean towards the satellite. To straighten it we
start **from the map**: for each of its pixels, which line and column of the radar image show this place?

![Four places followed from the map to the radar image](docs/img/09_map_question.png)

1. the map pixel gives a longitude and a latitude;
2. the terrain gives its height above the sea; the *geoid* turns it into a height above the ellipsoid, the reference of the
   orbit (up to 100 m apart; the ~50 m of France would shift a Stripmap S1 image by ~115 m);
3. the orbit says when the satellite passed beside this point, and how far (zero Doppler, as for [your area](#focusing-only-your-area-at-full-resolution));
4. time and distance give the line and the column. The pulse was sent ~5 ms before the packet that contains its echo is
   dated: the satellite flew on meanwhile, ~17 m, which is corrected;
5. the image is read there, averaged to the size of a map pixel.

![Without and with the terrain](docs/img/10_map_relief.jpg)

![Before, after, and what the relief hides](docs/img/11_map_result.jpg)

| Output | |
|--------|---|
| `map/index.html` | the image over OpenStreetMap, a satellite picture or a relief map: opacity, polarisations, with / without the relief |
| `map/<pol>.tif` | GeoTIFF (dB, not calibrated, EPSG:3857), for QGIS |
| `figures/map_1..6_*.png` | the steps: the question, the line / column table, the effect of the relief, the result, the position check, what zooming in shows |

- **Layover** (orange): a slope steeper than the incidence angle; its top is closer to the radar than its foot, several places
  fall in one pixel and can't be separated. The bright smears are that energy spread again over the slope. **Shadow** (blue):
  not lit at all. Only the slopes themselves are marked, not the ground around them that shares their pixels.
- **Is it in the right place?** The log and `map_5_check.png` compare the brightness of the slopes with what the terrain
  predicts. It needs relief; expect about one terrain pixel (20 to 40 m). On a plain, look at the coast or the rivers.
- **Zooming in**: on the page and in the app, the deepest zoom has pixels at least as small as a radar sample (~3.4 m in
  Stripmap), so nothing is averaged away. The GeoTIFF, the figures and the "without the relief" layer keep the bigger pixels
  of the whole map, which must fit in memory (13.5 m for a full Stripmap block). A simulated block of 7000 x 21000 samples takes
  about 30 s more and 250 MB of disk per polarisation. Beyond a billion pixels the last zoom is skipped, and the log says it.
  A map made before this existed is made again when you click *On the map* in the app.
- **Several dates** fall on exactly the same pixels: the grid is that of web maps, always the same for a given zoom.
- **The phase** is not on the map: for one image it is random (speckle). An [interferogram](#two-dates-the-interferogram) is computed in
  radar geometry first, then projected with the same kind of table.
- Not corrected: the delay in the air (~2.5 m of distance, so ~5 m on the ground).
- The terrain comes from the same public tiles as above (up to 150 for a full swath, only tile numbers are sent);
  `--height 150` downloads nothing. A block of 7000 x 21000 pixels takes about a minute and 5 GB of memory.

The code: `mapping.py` (the five steps), `catalog/geoid.py`, `mapping_export.py` (files), `mapping_viz.py` (figures).

### Two dates: the interferogram

```bash
uv run sarfocus ifg --demo --open             # no product? two passes over Ischia, simulated from its real terrain
uv run sarfocus ifg --demo --bn 40 --days 36  # the same with another Bn and Bt: compare them
uv run sarfocus ifg --demo --mode iw --bn 60  # IW: three bursts over the mountains around Briançon, with another air on the second day
uv run sarfocus pairs                         # which of your focused images can interfere? Bn and Bt of each pair
uv run sarfocus ifg 0 --open                  # pair number 0 of that list (or two product names)
```

The phase of one image looks like noise. Two images of the same place, taken from almost the same point of the sky, have
the *same* noise: subtract the phases, and a difference of distances is left. One colour cycle ("fringe") = half a wavelength = 2.8 cm.
Phases are drawn in *jet*: green = 0, red = longer path, blue = shorter. +π (red) and -π (blue) are the same angle: a line where red touches blue is not a
cliff, only the start of another turn.

![One phase is noise, the difference of two is not](docs/img/12_ifg_why.png)

Two numbers describe a pair:

- **Bn**, the normal baseline: how far apart the two satellites were, across the line of sight. It sets how strongly the relief
  shows: one fringe every ~90 m of height for 150 m, every ~320 m for 40 m.
- **Bt**, the temporal baseline: the days in between. The longer, the more the ground changed, and the lower the *coherence*.

![Bn and Bt](docs/img/13_ifg_baselines.png)

| Figure (`ifg_*.png`) | The question |
|--------|--------------|
| `1_baselines` | How far apart were the two passes, and what does it change? |
| `2_coregistration` | Do both images show the same ground in each pixel? 1/10 pixel is needed |
| `2b_seams` | IW and EW only: are the bursts aligned to 1/1000 line? See [below](#iw-the-seams-between-the-bursts) |
| `3_why` | Why subtract two noises? |
| `4_flat_earth` | Where do most fringes come from? From the geometry: computed, removed |
| `5_relief` | Are the remaining ones the relief? Compared with the terrain model, then removed |
| `6_coherence` | Where can the phase be trusted? What does the filter do? |
| `7_result` | The result, north up |
| `8_altitude` | Does the phase left follow the altitude? Before and after removing it. See [below](#the-air-phase-against-altitude) |
| `9_refraction` | How did the refractive index of the air change with height? |

![From the relief to the movement](docs/img/14_ifg_result.jpg)

**In the app**, the *Interferograms* button opens a separate screen: a chart of your images (Bt from left to right, Bn from bottom
to top; click two dots to choose a pair), the list of interferograms, and a viewer that shows **one step at a time**, with a
curtain to compare two steps and a slider to hide what is not coherent. If you want, the filtered fringes of one interferogram
at a time go on the map (*show on the map*), transparent where the coherence is low.

![The interferogram screen of the app](docs/img/15_ifg_app.png)

To make one with **real images**: search SM or IW over your area, tick two dates *of the same row* of the timeline (same relative orbit), download both,
and focus both on the *same area*. The files go to `outputs/interferograms/<pair>/`; `index.html` is the viewer, and works on its own.

- One real IW pair went through (Briançon, coherence 0.48), not compared with another processor; no real SM pair yet. The demos draw their images directly; two tests also send two passes through raw data and our own
  focusing (Stripmap, and three IW1 bursts).
- In the demo, the relief is real, but the orbits, the fields and the 5 cm of uplift are invented. The air too, over Briançon (`--dn`
  changes it); over Ischia there is none. In a real interferogram, the atmosphere adds slow variations of phase, often as large as a small movement:
  one pair alone can't tell them apart, except for [the part that follows the altitude](#the-air-phase-against-altitude).
- **The orbits** of the raw data are a few metres wrong: the images are aligned on their own speckle, and the few parallel fringes this error leaves are
  measured and removed. A very wide movement would look the same: `--keep-ramp` keeps them.
- A full Stripmap block (7000 x 21000 samples) takes 2 to 3 minutes and about 4 GB of memory; your area alone, much less.
- The phase is not unwrapped: you see fringes, not metres. No common-band filter.

#### IW: the seams between the bursts

In IW the beam rotates during each burst, so the Doppler centroid runs over ~5000 Hz, then jumps back at the next burst. Reading an
image a little too early or too late then gives a phase error *proportional to this Doppler*: with only 1/50 of a line (28 cm), a false slope in each
burst and a jump of 1.2 rad at each seam. In Stripmap the same error would not be seen.

![The seams of the bursts](docs/img/16_ifg_seams.png)

- Each burst is resampled on its own, with its running Doppler removed before and put back after (`features/strips.py`).
- Two bursts see the ground around their seam, with Doppler centroids ~5000 Hz apart. Relief and movement are the same for both, so the
  difference of their two interferograms shows only the error of alignment, to better than 1/1000 line (*Enhanced Spectral Diversity*).
  The focusing now keeps these shared lines: **IW images focused before this must be focused again**.
- The area must contain a seam (bursts are ~20 km long). If not, the alignment stays that of the patches, about 1/100 line, and a slow
  variation of up to ~1 rad from top to bottom can be left.
- One interferogram per sub-swath: `--pol vv_iw2` chooses. They are not merged. EW uses the same code but was not tested, even simulated.

#### The air: phase against altitude

Air slows the wave down a little, and a summit has less air above it than a valley. If the air changed between the two dates (humidity,
mostly), the phase follows the altitude, even where nothing moved:

![Before, model, after](docs/img/17_air_altitude.jpg)

The phase is wrapped and turbulence bends it from one side of the image to the other, so no line is fitted through the whole image: each pixel is compared
with its neighbours, within ~2 km. Every slope is tried, and the one that makes neighbours agree best is kept (bottom right). It tells something about the
air: from one altitude to the next, the only difference is the slice of air in between, so **the slope of the phase at an altitude is the change of the
refractive index at this altitude**:

`d(phase)/dh = -4π/λ × 10⁻⁶ / cos(incidence) × ΔN`, with n = 1 + N/10⁶

![The change of refractive index with height](docs/img/18_air_refraction.png)

- ΔN is the *difference* between the two dates, not the index itself (N is about 300 at sea level). ΔN = +10 over 1000 m = 1.2 cm of path.
- What stays is the turbulence, which does not follow the altitude: that needs a weather model or a stack of images.
- **When not to believe it**: a movement that grows with altitude looks the same. `sarfocus ifg --demo` (Ischia) has no air, only a summit that rises: a slope
  comes out, but it helps in less than half of the image. The log and the figures then say *not reliable* (limit: 65 % of 25 blocks, our choice).
- 1 m of error on Bn makes a false ΔN of ~1.7. It would also tilt the image from near to far range: this tilt is measured, and its ΔN is
  given, and subtracted when the tilt is more than half a fringe.
- **The uncertainty** comes from drawing the blocks of the image at random and searching again (bootstrap), times 2: simulated pairs with a known air showed that the
  bootstrap alone is too optimistic.
- Checked on simulated air. On a first real pair (Briançon, July 2023, 12 days, Bn = 13 m) the trend is clear, but nothing independent has confirmed it: a
  weather model would.

In the viewer, this is step 5, *Altitude trend removed*. The result goes in `ifg.json` too (`atmosphere`). The code: `features/atmosphere.py`, `features/atmosphere_viz.py`.

The code: `features/baseline.py` (Bn, Bt), `features/interferogram.py` (the steps), `features/strips.py` (bursts), `features/pairs.py`, `features/pair_demo.py` (the simulated
passes), `features/interferogram_viz.py` (figures), `features/interferogram_export.py` (viewer and files).

### Finding ships

```bash
uv run sarfocus ships --demo                  # 15 ships of 12 to 330 m, half in calm water, half in the wind
uv run sarfocus ships --demo --pfa 1e-4       # accept more false alarms: what do we gain?
uv run sarfocus ships --demo --wind-db -8     # a stronger wind
uv run sarfocus ships --demo coast --open     # 8 ships around Ischia: land masked, ships on the map (downloads terrain tiles)
uv run sarfocus ships --open                  # your focused image, SM or IW (the newest; or give a product, --pol)
```

The sea sends the wave away, a ship sends it back: it is bright. But the wind makes the sea brighter too, so no fixed threshold is right
everywhere. A **CFAR** detector (*constant false alarm rate*) compares each pixel to the sea *around it*, in a ring with a hole that keeps the
ship out of its own background:

![Fixed thresholds and CFAR](docs/img/19_ships_fixed.jpg)

You choose the false alarm rate (`--pfa`, 1e-6 = one sea pixel out of a million), and the threshold follows from the way the sea fluctuates:
speckle (measured on the image: 4 averaged pixels are worth only 2.6 independent looks) times waves (the *K distribution*).

| Figure (`ships_*.png`) | The question |
|--------|--------------|
| `1_sea` | Can you see the ships? |
| `2_fixed` | Why not one threshold for the whole image? |
| `3_windows` | Where is the sea measured? Why a hole, why a second pass? |
| `4_tail` | Where to put the threshold? Speckle alone gives ~40 times too many false alarms |
| `5_grouping` | How do bright pixels become one ship, with a size? |
| `6_score` | What was found, what was missed, and what does the threshold change? |

![Found, missed, false alarms](docs/img/20_ships_score.jpg)

#### A real scene in IW: the Strait of Hormuz

```bash
uv run sarfocus search "56.2,26.3,56.8,26.7" --mode iw --start -2m --min-coverage 90
uv run sarfocus download 0                    # a number of the list, with VV+VH if possible
uv run sarfocus focus 0 --pols vh             # only this area, every sub-swath that sees it
uv run sarfocus ships 0 --open
```

- **VH** (or HV) is searched first in IW and EW: the sea is darker there, ships less so. `--pol vv` for the other one.
- 1 line x 3 or 4 columns are averaged (about 15 m x 15 m). Lines are never averaged: the Doppler runs with time inside a burst.
- The sub-swaths are searched one after the other. Where they overlap, a ship is counted once.
- **Ghosts**: a very bright ship appears again, much weaker, ~5 km before and after its place along the track, because the Doppler is only known modulo the
  pulse rate (*azimuth ambiguities*). Detections at this distance from a ship at least 15 dB brighter are in grey: *perhaps a ghost*. They are not removed.

#### Around a coast: land mask and positions

Land is full of bright points: without a mask, 67 "ships" around Ischia instead of 8. The terrain model says where the land is, but the radar image is
not a map: the top of a cliff is closer to the satellite than its foot, so it is drawn *over the sea*, `height / tan(incidence)` too close to the radar
(290 m for 200 m of cliff). Each piece of land is therefore sent to its place in the image with its height, then a margin of 100 m is added (`--margin`).

![Land mask in the geometry of the radar](docs/img/21_ships_land.jpg)

| Figure | The question |
|--------|--------------|
| `ships_7_land` | Where is the land in the radar image? |
| `ships_8_map` | Where are the ships on the map? |
| `ships_9_chips` | Do they look like ships? One small picture each |

![The ships on the map](docs/img/22_ships_map.jpg)

A real image gives `ships_4_tail` (does the law fit *this* sea? look at it first), 7, 8 and 9. `outputs/<product>/ships/index.html` is a map where a click on
a ship shows its picture; `ships.geojson` opens in QGIS. A block of 7000 x 21000 samples takes about 40 s and 4 GB of memory (without the time to load it).

The code: `features/ships.py` (detector), `coast.py` (land, positions), `ships_demo.py`, `ships_viz.py`, `ships_export.py`.

- **Checked on simulated images only.** The brightness of the sea and of the ships is invented, and the waves follow the law the detector supposes: this shows that the
  detector is right, not how well it works on a real sea.
- **IW** was tested on raw echoes simulated by us (five ships, three short bursts: positions within 12 m). Our IW focusing has never been compared with ESA's; EW: same
  code, never tested.
- **Close to the coast**: ships in a harbour or in the margin are lost with the land (one of the eight in the demo); land below 0.5 m is not known by the
  terrain model. Detections less than 500 m from land are in yellow: check them first. Groups longer than 600 m are not counted as ships: they are in
  dashed purple on the map.
- Bright land can come back as ghosts on the sea too: not flagged.
- Buoys, platforms and wind turbines are bright too: they are in the list.
- No calibration is needed: only the ratio to the surroundings counts.
- The size is that of the pixels less than 20 dB below the brightest one: with all the bright pixels, the side lobes of a very bright ship made it hundreds of
  metres too long, and the largest ships of the first real image (Strait of Hormuz) were thrown away. It stays approximate, and too big for the width (a ship is only a few pixels wide).
- A moving ship appears at the wrong place along the track, often by hundreds of metres: its position on the map is wrong by
  as much. Neither simulated nor corrected.

### Where things go

```
data/                       downloaded products (*.SAFE) and search.json
outputs/search/             maps and timeline of the last search
outputs/<product>/figures/  one PNG per step of decode / focus (the pedagogic part)
outputs/<product>/fullres/  the image with every pixel: PNG, and a page to zoom in it
outputs/interferograms/<pair>/   viewer (index.html), figures, ifg.npz
outputs/<product>/map/      the image on the map: web page, tiles, GeoTIFF
outputs/<product>/slc_<pol>.npz   focused SLC + its metadata (Stripmap)
outputs/<product>/slc_<pol>_<beam>.npz   the same in IW / EW (iw1, iw2...) and WV, one per sub-swath or vignette
```

Run `sarfocus` from the repository folder, or point it elsewhere with `--workspace DIR`
or `SARFOCUS_HOME=DIR`. `data/` and `outputs/` are git-ignored.

### Using an SLC in Python

```python
from sarfocus.slc import SLC
slc = SLC.load("outputs/<product>/slc_hh.npz")
slc.data                    # (n_azimuth, n_range) complex64
slc.meta                    # wavelength, PRF, pixel spacing, incidence, orbit, footprint, windows...
amp_db = slc.multilook(4, 1).intensity_db()   # speckle-reduced amplitude
phase = slc.crop((1000, 1300), (5000, 5300)).phase()
```

Every number the focusing used travels with the image, so the next steps (interferograms
between two dates of the same relative orbit, and later segmentation: `sarfocus/features/`)
can start from `SLC` objects without going back to Level-0.

## Installing (local VS Code)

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
   uv sync --extra fast         # .venv with the package, the `sarfocus` command, numba, pytest, ipykernel
   ```
3. Run things through `uv run` (no need to activate the venv):
   ```bash
   uv run pytest                              # all tests (the end-to-end ones need the `fast` extra)
   uv run sarfocus demo                       # writes outputs/S1X_DEMO_RAW/figures/*.png
   uv run python examples/01_point_targets.py # the textbook version on 3 simulated points
   ```
4. Open the folder in VS Code: it uses `.venv` and the pytest config from `.vscode/settings.json`.

### Troubleshooting

- `Failed to uninstall sarfocus-0.1.0 ... missing RECORD` on every `uv` command: the `.venv` holds
  a broken old install of the package (e.g. from a `pip install` into it). Rebuild it once:
  `rm -rf .venv && uv sync --extra fast`.
- `sarfocus: command not found`: run it as `uv run sarfocus ...` (or activate `.venv`).

### Day-to-day maintenance

| Task | Command |
|------|---------|
| Add a dependency | `uv add xarray` (dev only: `uv add --dev ruff`) |
| Remove a dependency | `uv remove xarray` |
| Upgrade everything within the constraints | `uv lock --upgrade && uv sync` |
| Check the lock file matches `pyproject.toml` | `uv lock --check` |

Commit `pyproject.toml` and `uv.lock` together whenever they change.

## The focusing steps in detail

The examples in `examples/` do the same as `sarfocus decode` / `sarfocus focus` and are
there to be read and changed; the code of each step is in `sarfocus/pipeline.py`.

### Decoding it (step 0)

```bash
uv run sarfocus decode                                 # newest .SAFE in data/, 4096 echoes from the middle
uv run sarfocus decode --pol hv --count 8000 --save    # --save: keep the echoes as .npz
uv run python examples/02_decode_level0.py --demo      # no product? encode + decode a synthetic one
```

It prints a summary of the product and writes one figure per sub-step in `outputs/<product>/figures/`:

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

With `--save` the decoded echoes go to `outputs/<product>/raw_<pol>_<first>_<count>.npz`; load them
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
uv run sarfocus focus                              # newest .SAFE in data/, all polarisations, 8192 echoes
uv run sarfocus focus 3 --count 12000 --pols hh    # product #3 of the last search
uv run sarfocus focus --no-plots                   # only the SLCs
uv run sarfocus demo                               # small synthetic product, no download needed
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

Figures written to `outputs/<product>/figures/`:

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

(The commands above focus a block of echoes only when no area is known, see
[your area](#focusing-only-your-area-at-full-resolution).)

The SLCs are saved as `outputs/<product>/slc_<pol>.npz` (complex64, only the fully focused rows, metadata inside:
`SLC.load(path)`); `sarfocus show` draws a quick look of one.
Memory: about two complex matrices of `count x range samples x 8 bytes` at once (8192 x 25000 is about 3.3 GB).

What is simplified for now: Doppler ambiguity assumed 0 (Sentinel-1 is yaw-steered), no secondary range
compression, one Vr per range for the whole block, no antenna pattern or radiometric calibration.
In the `--demo` scene the clutter is sparse, so the -60 dB range sidelobes of the bright points show up as
faint horizontal lines; on a real, dense scene they are hidden.

## Is it right? Our image against ESA's

```bash
uv run sarfocus compare --demo          # on a synthetic pair, no download
uv run sarfocus compare --download      # the newest Stripmap product, already focused: finds and downloads ESA's SLC of the same acquisition
uv run sarfocus compare 3 --pol hv --esa data/S1C_S1_SLC__1SDH_....SAFE      # or choose everything
```

ESA also turns the same raw data into an SLC. Both images come from the **same echoes**, so even the speckle
must be identical, in amplitude *and* in phase: multiply one by the conjugate of the other and you
should get one flat colour. It is an interferogram between two *processors*, and what is not flat is our error (or theirs).

![Right, a wrong velocity, lost echoes](docs/img/08_how_to_read_comparison.png)

| Figure (`compare_*_<pol>.png`) | The question |
|--------|--------------|
| `0_verdict` | Every test at a glance: good, to watch, wrong |
| `1_position` | Is every pixel in the right place? Shift of 144 patches, to a small fraction of a pixel |
| `2_images` | Both images, their coherence, their phase difference |
| `3_speckle` | The same down to the single pixel |
| `4_filters` | The difference between the two focusing filters: a parabola along Doppler is a wrong Vr, given in m/s |
| `5_points` | How sharp are the brightest points? |
| `6_orbit_doppler` | Our orbit and Doppler centroid against ESA's |

The numbers are in `outputs/<product>/compare_<pol>.json`. What is *not* an error:

- **A constant phase**: it disappears in any interferogram. We have -pi/4, from the azimuth FFT (stationary phase), which our filter does not compensate.
- **~2.8 ms (~19 m) in azimuth**: ESA dates its lines half an echo travel time earlier than the packets do. The verdict removes it.
- **The delay inside the instrument** *was* an error: the signal spends ~0.4 us in the electronics, which made
  our first real image 62 m too far. It is now removed (`INTERNAL_DELAY_S` in `level0/constants.py`), and the
  comparison prints the value ESA measured for your product next to ours. About -2.3 m remain on that image; we
  don't know why yet. ESA's processor also adds an "SWST bias" that its annotations do not give: a possible cause, not verified.
- **A coherence below 1**: ESA keeps a narrower Doppler band and uses another window. The best possible value is
  computed from the two spectra, and that is what ours is compared with.
- **Wider points**: our Hamming window is gentler (lower sidelobes, wider peak); this is taken into account too.

The limits between good / to watch / wrong are our own choices (`validate/compare.py`), not an ESA standard. Only Stripmap for now.
`examples/06_read_the_comparison.py` makes the figure above. The code is in `src/sarfocus/validate/`.

## The other modes: IW, EW and WV

`sarfocus focus` reads the mode in the packet headers and picks the algorithm:

| Mode | Swath | What the antenna does | Focusing |
|------|-------|-----------------------|----------|
| SM, Stripmap | 80 km | one fixed beam, always on | the Range-Doppler Algorithm above |
| IW, Interferometric Wide | 250 km | jumps between 3 sub-swaths, and rotates backward to forward during each ~1 s burst (**TOPS**) | TOPS, burst by burst, then stitching |
| EW, Extra Wide | 400 km | the same with 5 sub-swaths, faster rotation | same code as IW |
| WV, Wave | 20 x 20 km | a small fixed-beam image every 100 km, near then far range | Stripmap on each vignette |

```bash
uv run sarfocus demo --mode iw                          # synthetic product, also ew and wv
uv run sarfocus search "Toulouse" --mode iw             # real products
uv run sarfocus focus --swaths iw1,iw2 --bursts 2       # which sub-swaths, how many bursts of each (0 = all)
uv run python examples/04_tops_explained.py             # why TOPS needs its own algorithm, on 17 points
uv run python examples/05_focus_all_modes.py            # the four modes one after the other
```

**Why IW and EW need their own algorithm.** The rotation of the beam sweeps the Doppler over 3 to 4
times the PRF, so the spectrum is folded several times. And a ~0.8 s burst shows ~3 s of ground,
so the image is folded too. With the Stripmap algorithm only the middle of the burst comes out right:

![One burst focused as Stripmap, then as TOPS](docs/img/04_tops_why.png)

The code is in `src/sarfocus/tops/`:

| Step | What happens | Module |
|------|--------------|--------|
| 0 | Find the bursts of each beam in the packet headers | `level0/bursts.py` |
| 1-2 | Orbit, velocities, range compression: as in Stripmap. Before it, the small constant added by the receiver is removed: it would draw ~3 faint bright bands per burst on a dark sea. **IW and EW images focused before this must be focused again** to lose them | `stripmap/`, `process.py` (`remove_offset`) |
| 3 | How fast does the beam turn? Known rate of the mode, checked against the Doppler measured in the data | `steering.py` |
| 4 | Unfold the Doppler: remove the sweep (deramp), zero-pad the spectrum, put the sweep back (reramp) | `focus.py` |
| 5-6 | RCMC and matched filter: as in Stripmap, over a much wider Doppler band | `focus.py` |
| 7 | Unfold the time: a chirp transform instead of the inverse FFT. Its output lines fall on one common grid | `focus.py` |
| 8 | Stitch the bursts, cut in the middle of their overlap (no interpolation needed) | `process.py` |
| 9 | Show the sub-swaths side by side on the ground | `viz.py` |

![Unfolding the Doppler, then the time](docs/img/05_tops_unfolding.png)

| Figure | What you see |
|--------|--------------|
| `focus_0_scan.png` | Which beam is on at which time, the Doppler sweep, the ground covered by each burst |
| `focus_1`, `focus_2` | Orbit, geometry (as in Stripmap) |
| `focus_3_steering.png` | The Doppler measured in the data, folded in the PRF, then unfolded, against the expected rotation |
| `focus_4_unfolding.png` | Steps 4 and 7 (above) |
| `focus_5_burst_pipeline.png` | One burst through every step |
| `focus_6_target.png` | One bright point: migration, focus, sharpness |
| `focus_7_stitching_<pol>.png` | From bursts to a continuous strip |
| `focus_8_merged_<pol>.png` | The sub-swaths side by side |
| `focus_0_leapfrog.png`, `focus_9_vignettes_<pol>.png` (WV) | The two alternating beams; every vignette with its swell spectrum (wavelength and direction of the waves) |

What to know:

- **Not run on a real IW, EW or WV product yet.** Tests and demos use simulated echoes with the
  timing of the real modes. The rotation rates of IW1, IW2 and EW1 come from ESA annotations; the others are
  marked `approx` in `modes.py`, and step 3 corrects a wrong rate when the data clearly says so
  (it prints the difference).
- Each sub-swath has its own SLC file, as in ESA products; the merged view is only a figure.
- By default 3 bursts per sub-swath are focused (~60 km along track); a full-size IW burst takes about 20 s on 4 cores.
- Simplified: same points as in Stripmap. The missing secondary range compression costs up to ~0.8 rad at the
  band edges at the ends of an IW burst, and without the antenna pattern the bursts keep a slight brightness variation.

## Layout

To change the code (or to brief an AI assistant): [AGENTS.md](AGENTS.md) has the decisions, the conventions and
what is validated or not. `CLAUDE.md` only points to it.

```
src/sarfocus/
    cli.py           the `sarfocus` command
    net.py           retries and clear messages when the network drops
    app/             `sarfocus app`: local web page (map, dates, results, download, focus)
    catalog/         where + when: AOI parsing, Copernicus search and download, maps / timeline
    level0/          step 0: Level-0 packets -> raw echoes (+ manifest.safe: time, orbit, footprint)
    validate/        `sarfocus compare`: our SLC against ESA's
    modes.py         the four acquisition modes: beams, timing, rotation, one-line explanations
    stripmap/        steps 1-6 on real data: orbit, Doppler, squinted Range-Doppler Algorithm, plots
    tops/            IW and EW: rotating beam, bursts, stitching, plots
    wave.py          WV: vignettes and swell spectrum
    demo.py          synthetic products of every mode
    pipeline.py      the chain as two functions: decode_product, focus_product (any mode)
    geocode.py       an area on the map -> its place in the radar image (SAR-coding)
    mapping*.py      the SLC -> an image on the map: computation, files, figures, simulated example
    fullres.py       the SLC as a picture, one pixel per sample, and its zoom page
    slc.py           the SLC object (data + metadata): amplitude, phase, multilook, crop, save/load
    features/        what SLCs are used for: interferograms and coherence, ships (next: calibration, segmentation)
    workspace.py     data/ and outputs/ folders
    (focus.py, simulate.py, rcmc.py, ...: the textbook RDA on simulated point targets)
examples/            the same steps as readable scripts
tests/               pytest: simulated targets, decoder, catalogue (offline), whole chain
scripts/             the original shell download helper
docs/img/            figures shown in this README
```
