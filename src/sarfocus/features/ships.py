"""Finding ships: which pixels are too bright to be the sea?

The sea sends most of the wave away, like a slightly rough mirror: it is dark. A ship is made of metal walls and
corners that send it back to the radar: it is bright. So: keep what is brighter than some threshold. But which one?

**A fixed threshold fails.** The wind makes the sea rougher and brighter, by 5 to 10 dB inside one image. A threshold
fit for the calm water finds thousands of false ships in the wind; one fit for the wind misses the small boats in
the calm water.

**CFAR** (Constant False Alarm Rate) compares each pixel to the sea *around it*:

    1. average a few pixels                   I = <|s|^2>                       less speckle (`looks`)
    2. mean of a ring of sea around it        m = mean of I in the ring         the local brightness of the sea
           +-----------------+
           |  ring: the sea  |     the hole ("guard") must be large enough to hold the ship: otherwise the ship is
           |    +-------+    |     counted in its own background, which hides it
           |    | guard |    |
           |    |   x   |    |
           |    +-------+    |
           +-----------------+
    3. ratio                                  r = I / m                         ~1 on the sea, whatever the wind
    4. threshold                              r > T, with P(sea gives r > T) = `pfa`
    5. neighbours are grouped                 one group of bright pixels = one ship

`pfa` is what we choose: 1e-6 means that one sea pixel out of a million is wrongly called bright. T follows from it, if we
know how the sea fluctuates:

- speckle only: an average over L independent looks has a mean of 1 and a variance of 1/L (`look_weights`);
- but the waves make some patches brighter than others. If this *texture* follows a Gamma law (shape nu, small = rough),
  the product is the **K distribution**: variance (1 + 1/L)(1 + 1/nu) - 1, and a much longer tail. The threshold for speckle
  alone would then be too low.

L is measured on the speckle (pixels are finer than the resolution, so 4 averaged pixels are not 4 looks), nu comes from the variance of r on the sea.

A second pass removes from the rings what the first pass found, so that a big ship does not hide a small one next to it.

Land is much brighter than the sea and would be full of "ships": coast.py makes the mask (`water`), and gives each ship its
longitude and latitude.

What is NOT done:
one nu for the whole image (in the demo, up to ~2 times more false alarms
than asked in the wind); the mean of the ring is taken as exact (it holds thousands of pixels). A buoy, a wind
turbine or a platform is bright too: the detector finds bright objects, it does not know what they are. A ship that moves
is drawn at the wrong place along the track (hundreds of metres): not corrected.
No calibration is needed: a ratio does not care about the unit.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.ndimage import binary_dilation, find_objects, label, uniform_filter
from scipy.special import gammaincinv

PFA = 1e-6                 # of a pixel, to start a detection
PFA_GROW = 1e-3            # its neighbours only need this much: they are next to something bright
GUARD_M, RING_M = 150.0, 400.0      # half sides of the hole and of the ring, on the ground
SIZE_DB = 20.0             # the size of a ship: its pixels less than this below its brightest one (side lobes are lower)
MIN_WATER = 0.2            # share of the ring that must be sea, else the pixel is not tested


@dataclass
class Ship:
    row: float             # centre, in lines and columns of the SLC
    col: float
    length_m: float        # of the bright group, on the ground: approximate (the resolution is not removed)
    width_m: float
    contrast_db: float     # brightest pixel against the sea around
    pixels: int            # averaged pixels in the group


@dataclass
class Detection:
    """Everything the figures need, step by step. Images are averaged: one pixel = `looks` samples of the SLC."""
    intensity: np.ndarray
    sea: np.ndarray        # step 2: mean of the ring
    ratio: np.ndarray      # step 3 (NaN: not tested)
    labels: np.ndarray     # step 5: 0 = sea, k = ships[k - 1]
    ships: list[Ship]
    looks: tuple[int, int]
    cell_m: tuple[float, float]             # ground size of an averaged pixel (azimuth, range)
    guard: tuple[int, int]                  # half sizes in averaged pixels
    ring: tuple[int, int]
    law: SeaLaw                             # how the sea fluctuates: speckle (L) and waves (nu)
    pfa: float
    threshold: float                        # T
    threshold_grow: float
    first_sea: np.ndarray = field(repr=False, default=None)      # step 2 before the second pass

    @property
    def tested(self) -> int:
        return int(np.isfinite(self.ratio).sum())


# ----------------------------------------------------------------------------- the law of the sea
def look_weights(data: np.ndarray, looks: tuple[int, int], block: int = 128, max_blocks: int = 200) -> np.ndarray:
    """An average of `looks` samples of speckle is a sum of independent exponential laws, but not all of the same weight:
    neighbours look alike, because the image is sampled finer than its resolution. The weights are the eigenvalues of
    the correlation matrix of these samples (sum = 1). Four independent looks: 1/4 each. Four copies of one look: 1, 0, 0, 0.

    The correlation is measured on blocks of the complex image; the half with the strongest peaks (ships) is left out."""
    la, lr = looks
    if la * lr == 1:
        return np.ones(1)
    n, k = data.shape[0] // block, data.shape[1] // block
    if n * k == 0:
        raise ValueError(f"the image is too small: at least {block} x {block} samples")
    at = [(i, j) for i in range(n) for j in range(k)]
    at = at[::max(1, len(at) // max_blocks)]
    spectra, peaks = [], []
    for i, j in at:
        x = data[i * block:(i + 1) * block, j * block:(j + 1) * block]
        p = np.abs(x) ** 2
        if p.mean() > 0:
            spectra.append(np.abs(np.fft.fft2(x)) ** 2 / p.mean())
            peaks.append(p.max() / p.mean())
    if not spectra:
        raise ValueError("the image is empty")
    calm = np.argsort(peaks)[:max(1, len(peaks) // 2)]
    rho = np.fft.ifft2(np.mean([spectra[c] for c in calm], axis=0))
    i, j = (v.ravel() for v in np.meshgrid(np.arange(la), np.arange(lr), indexing="ij"))
    w = np.linalg.eigvalsh(rho[i[:, None] - i, j[:, None] - j] / rho[0, 0].real)
    w = w[w > 1e-3 * w.max()]
    return w / w.sum()


class SeaLaw:
    """The law of r = I / m on the sea: speckle (`weights`) x waves (`nu`, inf = none)."""

    def __init__(self, weights, nu: float = np.inf):
        self.weights, self.nu = np.asarray(weights, float), nu
        # A sum of exponential laws = the time to go through a row of rooms, leaving room i after w_i on average.
        # P(sum > t) = probability of still being inside at t: a small matrix, applied again and again.
        rate = np.diag(-1 / self.weights) + np.diag(1 / self.weights[:-1], 1)
        self._t = np.arange(0, 80, 0.02)
        step, inside = expm(rate * 0.02), np.eye(self.weights.size)[0]
        logs = []
        for _ in self._t:
            total = max(inside.sum(), 1e-290)
            logs.append(np.log(total))
            inside = inside @ step
        self._log = np.array(logs)

    @property
    def enl(self) -> float:
        """Equivalent number of looks: how many equal ones would fluctuate as much."""
        return float(1 / (self.weights**2).sum())

    def speckle_tail(self, t):
        return np.exp(np.interp(t, self._t, self._log))

    def tail(self, t):
        """P(r > t): the K distribution when there are waves (nu finite) and all the looks are equal."""
        t = np.asarray(t, float)
        if not np.isfinite(self.nu):
            return self.speckle_tail(t)
        # mean of the speckle tail over all the possible brightnesses of the waves, cut in finer and finer slices of
        # probability towards the bright end, which is what makes the tail
        e = np.logspace(-14, np.log10(0.5), 400)
        p = np.concatenate([[0], e, 1 - e[-2::-1], [1]])
        texture = np.maximum(gammaincinv(self.nu, (p[1:] + p[:-1]) / 2) / self.nu, 1e-12)
        return (self.speckle_tail(t[..., None] / texture) * np.diff(p)).sum(-1)

    def threshold(self, pfa: float) -> float:
        """The T for which the sea gives r > T with the probability pfa."""
        if not 1e-10 <= pfa < 0.5:
            raise ValueError(f"the false alarm rate must be between 1e-10 and 0.5, not {pfa}")
        lo, hi = 0.0, 2.0
        while self.tail(hi) > pfa:
            hi *= 2
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.tail(mid) > pfa else (lo, mid)
        return hi

    def with_waves(self, variance: float) -> "SeaLaw":
        """The same speckle, with the nu that explains the variance of r measured on the sea."""
        extra = (1 + variance) / (1 + 1 / self.enl) - 1
        law = copy(self)
        law.nu = 1 / extra if extra > 1e-3 else np.inf
        return law


# ----------------------------------------------------------------------------- the detector
def choose_looks(slc) -> tuple[int, int]:
    """Lines x columns to average: about square on the ground, ~8 m in Stripmap, ~15 m in IW.

    IW and EW: only columns. Their lines are already longer than 4 columns, and the Doppler runs with time inside a
    burst: two lines are not compared, so it does not disturb the measure of the speckle (`look_weights`)."""
    if slc.meta.get("mode", "SM") == "SM":
        return 2, 2
    a, r = ground_cell(slc)
    return 1, max(1, round(a / r))


def average(data: np.ndarray, looks: tuple[int, int]) -> np.ndarray:
    """Step 1: mean of |s|^2 over blocks of `looks` samples."""
    la, lr = looks
    n, k = data.shape[0] // la, data.shape[1] // lr
    out = np.zeros((n, k), np.float32)
    for a in range(0, n, 512):                                                 # by strips: low memory
        x = data[a * la:min(n, a + 512) * la, :k * lr]
        out[a:a + 512] = (x.real**2 + x.imag**2).reshape(-1, la, k, lr).mean(axis=(1, 3))
    return out


def ring_mean(x: np.ndarray, sea: np.ndarray, guard, ring) -> np.ndarray:
    """Step 2: mean of x over the pixels of the ring where `sea` is True. A ring = a big box minus a small one.
    NaN where too little of the ring is sea."""
    def total(v, half):                                                        # outside the image: nothing
        size = [2 * h + 1 for h in half]
        return uniform_filter(v, size, output=np.float64, mode="constant") * np.prod(size, dtype=float)
    seen = sea.astype(np.float64)
    count = np.rint(total(seen, ring) - total(seen, guard))
    v = np.where(sea, x, 0).astype(np.float64)
    value = total(v, ring) - total(v, guard)
    full = np.prod([2 * h + 1 for h in ring]) - np.prod([2 * h + 1 for h in guard])
    ok = count >= MIN_WATER * full
    out = np.full(x.shape, np.nan, np.float32)
    out[ok] = value[ok] / count[ok]
    out[~(out > 0)] = np.nan
    return out


def ground_cell(slc, looks=(1, 1)) -> tuple[float, float]:
    """Size on the ground of an averaged pixel [m]: (azimuth, range)."""
    m = slc.meta
    inc = np.radians(np.mean(m["incidence_deg"]))
    return looks[0] * m["azimuth_pixel_m"], looks[1] * m["range_pixel_m"] / np.sin(inc)


def bright(ratio, t_seed: float, t_grow: float, min_pixels: int = 2) -> tuple[np.ndarray, int]:
    """Step 5: groups of neighbours above t_grow, one of them at least above t_seed. A hole of one pixel does not cut
    a ship in two: its bright points are often separated."""
    r = np.nan_to_num(ratio)
    grow = r > t_grow
    groups, n = label(binary_dilation(grow, np.ones((3, 3))), np.ones((3, 3)))
    groups[~grow] = 0
    keep = np.zeros(n + 1, bool)
    keep[np.unique(groups[r > t_seed])] = True
    keep &= np.bincount(groups.ravel(), minlength=n + 1) >= min_pixels
    keep[0] = False
    number = np.cumsum(keep) * keep
    return number[groups].astype(np.int32), int(keep.sum())


def detect_ships(slc, pfa: float = PFA, looks: tuple[int, int] | None = None, water: np.ndarray | None = None,
                 guard_m: float = GUARD_M, ring_m: float = RING_M, min_pixels: int = 2) -> Detection:
    """Steps 1 to 5 on an SLC. water: True where there is sea, same size as the averaged image (default: everywhere).
    looks: see choose_looks."""
    if ring_m <= guard_m:
        raise ValueError("the ring must be larger than the guard")
    looks = looks or choose_looks(slc)
    cell = ground_cell(slc, looks)
    guard, ring = (tuple(max(1, round(half / c)) for c in cell) for half in (guard_m, ring_m))
    i = average(slc.data, looks)
    if water is None:
        water = np.ones(i.shape, bool)
    elif water.shape != i.shape:
        raise ValueError(f"the water mask must have {i.shape} pixels, not {water.shape}")
    water = water & (i > 0)                                                    # 0 = no data
    law = SeaLaw(look_weights(slc.data, looks))

    # first pass: the rings as they are, only to know where NOT to measure the sea
    first = sea = ring_mean(i, water, guard, ring)
    clean = water
    for _ in range(2):
        r = np.where(water, i / sea, np.nan)
        v = r[clean & (r < 20)]                                                # 20: certainly a ship
        law = law.with_waves(float(v.var() / v.mean() ** 2))
        strong, _ = bright(r, law.threshold(pfa), law.threshold(max(PFA_GROW, pfa)), min_pixels)
        # second pass: the sea without them
        clean = water & ~binary_dilation(strong > 0, np.ones((3, 3)), iterations=2)
        sea = ring_mean(i, clean, guard, ring)
    r = np.where(water, i / sea, np.nan)
    v = r[clean & np.isfinite(r)]
    law = law.with_waves(float(v.var() / v.mean() ** 2))
    t, t_grow = law.threshold(pfa), law.threshold(max(PFA_GROW, pfa))
    labels, _ = bright(r, t, t_grow, min_pixels)
    return Detection(i, sea, r, labels, measure(labels, r, looks, cell), looks, cell, guard, ring, law, pfa, t, t_grow, first)


def measure(labels, ratio, looks, cell) -> list[Ship]:
    """Position and size of each group: the box around it, turned along its long axis.

    Not of the whole group: a ship 45 dB above the sea has side lobes (the cross around a bright point) that are 25 dB
    weaker than itself, but still 20 dB above the sea. They would make it hundreds of metres too long."""
    ships = []
    for k, box in enumerate(find_objects(labels), 1):
        y, x = np.nonzero(labels[box] == k)
        y, x = y + box[0].start, x + box[1].start
        w = ratio[y, x]
        pixels, body = y.size, w >= w.max() / 10 ** (SIZE_DB / 10)
        y, x, w = y[body], x[body], w[body]
        p = np.stack([y * cell[0], x * cell[1]])
        _, axes = np.linalg.eigh(np.cov(p) if y.size > 1 else np.eye(2))
        side = np.ptp(axes.T @ p, axis=1) + np.mean(cell)                      # + 1 pixel: from edge to edge
        row, col = (float((v * w).sum() / w.sum() * n + (n - 1) / 2) for v, n in ((y, looks[0]), (x, looks[1])))
        ships.append(Ship(row, col, float(side.max()), float(side.min()), float(10 * np.log10(w.max())), int(pixels)))
    return ships


# ----------------------------------------------------------------------------- is it right?
def score(ships, truth, slc, tolerance_m: float = 30.0) -> dict:
    """Compare with known ships, dicts with row, col, length_m. A detection counts if it is within half a length +
    tolerance of the ship; each one is used once, the nearest first."""
    cell = ground_cell(slc)
    pairs = []
    for a, s in enumerate(truth):
        for b, d in enumerate(ships):
            far = np.hypot((s["row"] - d.row) * cell[0], (s["col"] - d.col) * cell[1])
            if far < s["length_m"] / 2 + tolerance_m:
                pairs.append((far, a, b))
    match, used = {}, set()
    for _, a, b in sorted(pairs):
        if a not in match and b not in used:
            match[a] = b
            used.add(b)
    return {"found": match, "missed": [a for a in range(len(truth)) if a not in match],
            "false": [b for b in range(len(ships)) if b not in used]}
