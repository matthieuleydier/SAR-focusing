"""The measurements: how far is our image from ESA's?

Both images come from the *same echoes*, so this is not like comparing two photographs: even the
speckle must be identical, pixel by pixel, in amplitude and in phase. That makes a very sharp test.

    1. predict   the headers say which time and range each pixel has, in both images
    2. align     search the remaining shift: roughly on the amplitude, then to ~1/50 pixel with the
                 complex values, patch by patch                                      -> position
    3. subtract  resample ESA's image on our pixels, multiply by its conjugate: an interferogram
                 between two focusings of one acquisition. Perfect = one flat colour  -> phase
    4. spectrum  the same product in the frequency domain, averaged over the scene: what is left is
                 the difference between the two focusing filters. A parabola along Doppler = a wrong
                 velocity Vr, i.e. defocus                                           -> sharpness
    5. points    width of the brightest points in both images                        -> sharpness

Pixels: (i, j) is a line and a column of our image, (p, q) of ESA's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft

TAPS = 16
TILE = 512                    # the image is compared tile by tile: little memory is needed
LOOKS = 8                     # coherence and phase are averaged over 8 x 8 pixels


@dataclass
class Mapping:
    """Where our pixel (i, j) is in ESA's image:
        p = p0 + p_i i + p_j j        q = q0 + q_i i + q_j j
    From the headers first; `align` then adds what it measures."""
    row: np.ndarray           # p0, p_i, p_j
    col: np.ndarray           # q0, q_i, q_j

    def __call__(self, i, j):
        return self.row[0] + self.row[1] * i + self.row[2] * j, self.col[0] + self.col[1] * i + self.col[2] * j

    def plus(self, row, col) -> "Mapping":
        return Mapping(self.row + np.asarray(row), self.col + np.asarray(col))


def predict(meta: dict, esa) -> Mapping:
    """Step 1: same zero-Doppler time and same slant range = same pixel."""
    return Mapping(np.array([(meta["azimuth_time_s"] - esa.t_first) / esa.dt, 1 / meta["prf_hz"] / esa.dt, 0.0]),
                   np.array([(meta["r_first_m"] - esa.r_first) / esa.dr, 0.0, meta["range_pixel_m"] / esa.dr]))


# ----------------------------------------------------------------------------- resampling
def _sinc_weights(x: np.ndarray):
    """Positions x -> (first sample to read, (n, TAPS) weights) of a Kaiser-windowed sinc."""
    base = np.floor(x).astype(np.int64) - TAPS // 2 + 1
    d = x[:, None] - (base[:, None] + np.arange(TAPS))
    w = np.sinc(d) * np.i0(5.0 * np.sqrt(np.clip(1 - (d / (TAPS / 2)) ** 2, 0, 1))) / np.i0(5.0)
    return base, (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


def esa_on_our_grid(esa, m: Mapping, i0: int, j0: int, n: int, k: int, fdc_cycles: float) -> np.ndarray:
    """ESA's image at our pixels [i0, i0 + n) x [j0, j0 + k). Outside of its image: 0.

    Interpolating needs a spectrum centred on 0. In azimuth it is centred on the Doppler
    centroid: we remove this frequency (`fdc_cycles`, in cycles per line), interpolate, put it back."""
    i, j = i0 + np.arange(n), j0 + np.arange(k)
    p, _ = m(i, j0 + k / 2)
    _, q = m(i0 + n / 2, j)
    bp, wp = _sinc_weights(p)
    bq, wq = _sinc_weights(q)
    r0, r1, c0, c1 = bp.min(), bp.max() + TAPS, bq.min(), bq.max() + TAPS
    a, b = max(0, r0), min(esa.shape[0], r1)
    c, d = max(0, c0), min(esa.shape[1], c1)
    if b <= a or d <= c:
        return np.zeros((n, k), np.complex64)
    src = np.zeros((r1 - r0, c1 - c0), np.complex64)
    src[a - r0:b - r0, c - c0:d - c0] = esa.data[a:b, c:d]
    src *= np.exp(-2j * np.pi * fdc_cycles * np.arange(r0, r1))[:, None].astype(np.complex64)
    x = np.zeros((src.shape[0], k), np.complex64)
    for t in range(TAPS):
        x += src[:, bq - c0 + t] * wq[None, :, t]
    out = np.zeros((n, k), np.complex64)
    for t in range(TAPS):
        out += x[bp - r0 + t] * wp[:, t, None]
    return out * np.exp(2j * np.pi * fdc_cycles * p)[:, None].astype(np.complex64)


def common_area(m: Mapping, shape, esa_shape, margin: int = TAPS):
    """Rows and columns of our image that ESA's image also contains."""
    ends = []
    for (c0, c1), n, n_esa in (((m.row[0], m.row[1]), shape[0], esa_shape[0]), ((m.col[0], m.col[2]), shape[1], esa_shape[1])):
        ends.append((max(0, int(np.ceil((margin - c0) / c1))), min(n, int((n_esa - margin - c0) / c1))))
    return slice(*ends[0]), slice(*ends[1])


# ----------------------------------------------------------------------------- step 2: align
def _reduced(x, block: int) -> np.ndarray:
    n, k = x.shape[0] // block, x.shape[1] // block
    out = np.empty((n, k), np.float32)
    for a in range(0, n, 128):
        b = min(n, a + 128)
        out[a:b] = (np.abs(x[a * block:b * block, :k * block]) ** 2).reshape(b - a, block, k, block).mean(axis=(1, 3))
    return np.log(out + 1e-6 * out.mean() + 1e-30)                  # log: a few bright points must not decide alone


def coarse_shift(ours, esa, m: Mapping, block: int = 8, search=((512, 512), (4096, 1024), (10**9, 10**9))):
    """The shift (in ESA pixels) to add to the prediction, to ~`block` pixels: slide our reduced
    amplitude over ESA's and keep the best correlation. Starts near the prediction, then wider.
    Returns (dp, dq, contrast): contrast = height of the peak in standard deviations of the rest."""
    n, k = min(ours.shape[0], 4096), min(ours.shape[1], 6144)
    i0, j0 = (ours.shape[0] - n) // 2, (ours.shape[1] - k) // 2
    a = _reduced(ours[i0:i0 + n, j0:j0 + k], block)
    p0, q0 = (int(round(v)) for v in m(i0, j0))
    best = (0, 0, 0.0)
    for sp, sq in search:
        r0, r1 = max(0, p0 - sp), min(esa.shape[0], p0 + n + sp)
        c0, c1 = max(0, q0 - sq), min(esa.shape[1], q0 + k + sq)
        if r1 - r0 < 16 * block or c1 - c0 < 16 * block:
            continue
        b = np.concatenate([_reduced(esa.data[r:min(r1, r + 128 * block), c0:c1], block)
                            for r in range(r0, r1 - block + 1, 128 * block)])
        size = [sfft.next_fast_len(s + t) for s, t in zip(a.shape, b.shape)]
        A, B = sfft.rfft2(a - a.mean(), size, workers=-1), sfft.rfft2(b - b.mean(), size, workers=-1)
        c = sfft.irfft2(B * np.conj(A), size, workers=-1)
        u, v = np.unravel_index(np.argmax(c), c.shape)
        contrast = float((c[u, v] - c.mean()) / c.std())
        u, v = (w - s if w > t else w for w, s, t in zip((u, v), size, b.shape))
        if contrast > best[2]:
            best = (int(r0 + u * block - p0), int(c0 + v * block - q0), contrast)
        if best[2] > 12:
            break
    return best


def _correlation_peak(x, y, search: int, up: int = 32):
    """Shift (di, dj) of y with respect to x (same size, complex), and the coherence there.
    The correlation is computed for whole pixels, then finely around its peak."""
    n, k = x.shape
    X = np.fft.fft2(x) * np.conj(np.fft.fft2(y)) / np.sqrt((np.abs(x) ** 2).sum() * (np.abs(y) ** 2).sum() + 1e-30)
    c = np.abs(np.fft.ifft2(X))
    fi, fj = np.fft.fftfreq(n), np.fft.fftfreq(k)
    near = (np.abs(fi * n)[:, None] <= search) & (np.abs(fj * k)[None] <= search)
    u, v = np.unravel_index(np.argmax(np.where(near, c, 0)), c.shape)
    u, v = fi[u] * n, fj[v] * k
    s = np.arange(-up, up + 1) / up                                 # one pixel on each side, by 1/32
    fine = np.abs(np.exp(2j * np.pi * np.outer(u + s, fi)) @ X @ np.exp(2j * np.pi * np.outer(fj, v + s))) / (n * k)
    a, b = np.unravel_index(np.argmax(fine), fine.shape)

    def top(f, at):                                                 # parabola through 3 points
        if not 0 < at < 2 * up:
            return 0.0
        return 0.5 * (f[at - 1] - f[at + 1]) / (f[at - 1] - 2 * f[at] + f[at + 1])
    di, dj = u + s[a] + top(fine[:, b], a) / up, v + s[b] + top(fine[a], b) / up
    return -di, -dj, float(fine[a, b])


@dataclass
class Shifts:
    """Remaining shift of each patch, in ESA pixels, before the correction."""
    i: np.ndarray
    j: np.ndarray
    dp: np.ndarray
    dq: np.ndarray
    coherence: np.ndarray
    used: np.ndarray


def align(ours, esa, m: Mapping, fdc_cycles, patches: int = 12, size: int = 128) -> tuple[Mapping, Shifts, float]:
    """Step 2. Returns the corrected mapping, the shifts it was made from (with respect to the
    prediction m), and the contrast of the first, coarse, search."""
    dp, dq, contrast = coarse_shift(ours, esa, m)
    now = m.plus([dp, 0, 0], [dq, 0, 0])
    s = None
    for search in (24, 4):                                          # a second pass, closer to the solution
        rows, cols = common_area(now, ours.shape, esa.shape, margin=TAPS + 32)
        if rows.stop - rows.start < 2 * size or cols.stop - cols.start < 2 * size:
            raise ValueError("our image and ESA's have (almost) no ground in common: is it the right slice?")
        i = np.unique(np.linspace(rows.start, rows.stop - size, patches).astype(int))
        j = np.unique(np.linspace(cols.start, cols.stop - size, patches).astype(int))
        out = []
        for a in i:
            for b in j:
                f = float(fdc_cycles[b + size // 2])
                ramp = np.exp(-2j * np.pi * f * np.arange(size))[:, None]
                x = np.asarray(ours[a:a + size, b:b + size]) * ramp
                y = esa_on_our_grid(esa, now, a, b, size, size, f) * ramp
                di, dj, c = _correlation_peak(x, y, search)
                out.append((a + size / 2, b + size / 2, di * now.row[1], dj * now.col[2], c))
        o = np.array(out).T
        used = o[4] > max(0.3, 0.6 * np.percentile(o[4], 90))
        if used.sum() < 6:
            raise ValueError(f"the two images do not match (best patch coherence {o[4].max():.2f}): wrong product, or "
                             "a large error in the focusing. See the figures of `sarfocus focus` first")
        for _ in range(3):                                          # planes through the shifts, without outliers
            A = np.column_stack([np.ones(o.shape[1]), o[0], o[1]])
            fit = [np.linalg.lstsq(A[used] * o[4][used, None], v[used] * o[4][used], rcond=None)[0] for v in (o[2], o[3])]
            res = np.hypot(o[2] - A @ fit[0], o[3] - A @ fit[1])
            good = used & (res < 4 * np.median(res[used]) + 0.01)
            if good.sum() < 6:
                break
            used = good
        before = now
        now = now.plus(*fit)
        total = [np.array(before(o[0], o[1])[ax]) - np.array(m(o[0], o[1])[ax]) + o[2 + ax] for ax in (0, 1)]
        s = Shifts(o[0], o[1], total[0], total[1], o[4], used)
    return now, s, contrast


# ----------------------------------------------------------------------------- steps 3 and 4
@dataclass
class Comparison:
    rows: slice                          # the part of our image that was compared
    cols: slice
    coherence: np.ndarray                # LOOKS x LOOKS averages
    phase: np.ndarray                    # [rad], ours - ESA
    power_ours: np.ndarray
    power_esa: np.ndarray
    cross: np.ndarray                    # (range block, Doppler, range frequency): mean of FFT(ours) conj(FFT(ESA))
    spec_ours: np.ndarray                # (Doppler, range frequency): mean power spectra
    spec_esa: np.ndarray
    f_az: np.ndarray                     # Doppler - Doppler centroid [Hz]
    f_rg: np.ndarray                     # [Hz]
    block_cols: np.ndarray               # centre column of each range block
    total: dict = field(default_factory=dict)


def subtract(ours, esa, m: Mapping, fdc_cycles, prf: float, fs: float, n_blocks: int = 8, nfft: int = 256,
             progress=None) -> Comparison:
    """Steps 3 and 4, tile by tile: interferogram and coherence, spectra and cross-spectrum."""
    rows, cols = common_area(m, ours.shape, esa.shape)
    n, k = (rows.stop - rows.start) // LOOKS * LOOKS, (cols.stop - cols.start) // LOOKS * LOOKS
    if n < nfft or k < nfft:
        raise ValueError(f"only {n} x {k} pixels in common with ESA's image: focus a larger area")
    rows, cols = slice(rows.start, rows.start + n), slice(cols.start, cols.start + k)
    small = (n // LOOKS, k // LOOKS)
    s12, p1, p2 = np.zeros(small, np.complex64), np.zeros(small, np.float32), np.zeros(small, np.float32)
    n_blocks = max(1, min(n_blocks, k // nfft))
    cross = np.zeros((n_blocks, nfft, nfft), complex)
    spec1, spec2 = np.zeros((nfft, nfft)), np.zeros((nfft, nfft))
    centre, weight = np.zeros(n_blocks), np.zeros(n_blocks)
    taper = np.outer(np.hanning(nfft), np.hanning(nfft)).astype(np.float32)
    look = lambda x: x.reshape(x.shape[0] // LOOKS, LOOKS, -1, LOOKS).mean(axis=(1, 3))      # noqa: E731
    for a in range(0, n, TILE):
        for b in range(0, k, TILE):
            h, w = min(TILE, n - a), min(TILE, k - b)
            i0, j0 = rows.start + a, cols.start + b
            f = float(fdc_cycles[j0 + w // 2])
            x = np.asarray(ours[i0:i0 + h, j0:j0 + w])
            y = esa_on_our_grid(esa, m, i0, j0, h, w, f)
            at = (slice(a // LOOKS, (a + h) // LOOKS), slice(b // LOOKS, (b + w) // LOOKS))
            s12[at], p1[at], p2[at] = look(x * np.conj(y)), look(np.abs(x) ** 2), look(np.abs(y) ** 2)
            ramp = np.exp(-2j * np.pi * f * np.arange(nfft))[:, None].astype(np.complex64) * taper
            for u in range(0, h - nfft + 1, nfft):
                for v in range(0, w - nfft + 1, nfft):
                    X = sfft.fft2(x[u:u + nfft, v:v + nfft] * ramp, workers=-1)
                    Y = sfft.fft2(y[u:u + nfft, v:v + nfft] * ramp, workers=-1)
                    e = np.sqrt((np.abs(X) ** 2).sum() * (np.abs(Y) ** 2).sum())
                    if e == 0:
                        continue
                    z = min(n_blocks - 1, int((b + v + nfft / 2) / k * n_blocks))
                    cross[z] += X * np.conj(Y) / e              # each window counts the same, bright or dark
                    spec1 += np.abs(X) ** 2 / (np.abs(X) ** 2).sum()
                    spec2 += np.abs(Y) ** 2 / (np.abs(Y) ** 2).sum()
                    centre[z] += j0 + v + nfft / 2
                    weight[z] += 1
        if progress:
            progress((a + h) / n)
    ok = weight > 0
    coh = np.abs(s12) / np.sqrt(p1 * p2 + 1e-30)
    shift = np.fft.fftshift
    return Comparison(rows, cols, coh, np.angle(s12), p1, p2, shift(cross[ok], axes=(1, 2)) / weight.sum(),
                      shift(spec1) / weight.sum(), shift(spec2) / weight.sum(),
                      shift(np.fft.fftfreq(nfft, 1 / prf)), shift(np.fft.fftfreq(nfft, 1 / fs)), centre[ok] / weight[ok],
                      {"windows": int(weight.sum())})


def global_coherence(c: Comparison) -> tuple[float, float]:
    """(measured, best possible). ESA keeps a narrower band and weights the frequencies differently:
    even with a perfect phase the two images cannot be 100 % coherent. The spectra tell the limit:
        sum sqrt(P1 P2) / sqrt(sum P1  sum P2)
    The measured one is the same sum with the true cross-spectrum, phase errors included."""
    e = np.sqrt(c.spec_ours.sum() * c.spec_esa.sum())
    return float(np.abs(c.cross.sum()) / e), float(np.sqrt(c.spec_ours * c.spec_esa).sum() / e)


def filter_phase(c: Comparison, band_az: float, band_rg: float) -> dict:
    """Step 4: read the cross-spectrum.

    Along Doppler, phase(f) = a + b f + c f^2 per range block. b is a rest of shift, c is defocus.
    The matched filter is exp(-j pi lambda R f^2 / (2 Vr^2)) (small angles): with a wrong Vr,
        c = pi lambda R / Vr^3 * (our Vr - ESA's)          (see `vr_error`)
    f is measured from the Doppler centroid; around it the parabola has the same curvature."""
    in_az, in_rg = np.abs(c.f_az) < 0.45 * band_az, np.abs(c.f_rg) < 0.45 * band_rg

    def parabola(z, f, use):
        z = z * np.exp(-1j * np.angle(z[use].sum()))
        ph = np.unwrap(np.angle(z[use]))
        ph -= 2 * np.pi * np.round(np.median(ph) / 2 / np.pi)
        coef = np.polyfit(f[use], ph, 2, w=np.sqrt(np.abs(z[use])))
        return coef, ph - np.polyval(coef, f[use])
    out = {"az_curves": [], "az_quad": [], "az_rest": [], "in_az": in_az, "in_rg": in_rg}
    for z in c.cross:
        cut = z[:, in_rg].sum(axis=1)
        coef, rest = parabola(cut, c.f_az, in_az)
        out["az_curves"].append(cut)
        out["az_quad"].append(coef[0])
        out["az_rest"].append(float(np.std(rest)))
    cut = c.cross.sum(axis=0)[in_az].sum(axis=0)
    coef, _ = parabola(cut, c.f_rg, in_rg)
    out.update(az_quad=np.array(out["az_quad"]), rg_curve=cut, rg_quad=float(coef[0]),
               block_phase=np.unwrap([np.angle(z.sum()) for z in c.cross]))
    out["az_edge_rad"] = out["az_quad"] * (band_az / 2) ** 2          # error at the edge of the band
    out["rg_edge_rad"] = out["rg_quad"] * (band_rg / 2) ** 2
    return out


def vr_error(quad, wavelength: float, r, v: float) -> np.ndarray:
    """Velocity error (ours - ESA's) [m/s] that explains the parabola `quad` [rad/Hz^2] at range r."""
    return np.asarray(quad) * v**3 / (np.pi * wavelength * np.asarray(r))


def phase_trend(c: Comparison) -> dict:
    """What the phase difference does across the image. A constant is harmless (it disappears in any
    interferogram); a slope or a drift is reported, and so is the noise once they are removed."""
    z = np.exp(1j * c.phase) * c.coherence
    ref = z.sum()
    z = z * np.conj(ref) / np.abs(ref)

    def profile(axis, n=48):
        cut = np.array_split(np.arange(z.shape[axis]), min(n, z.shape[axis]))
        return np.unwrap([np.angle(np.take(z, k, axis=axis).sum()) for k in cut]), np.array([k.mean() for k in cut]) * LOOKS
    az, i = profile(0)
    rg, j = profile(1)
    az, rg = az - np.mean(az), rg - np.mean(rg)
    good = c.power_esa > np.median(c.power_esa)                     # not where there is only noise
    flat = np.angle(z * np.exp(-1j * (np.interp(np.arange(z.shape[0]) * LOOKS, i, az)[:, None]
                                      + np.interp(np.arange(z.shape[1]) * LOOKS, j, rg)[None])))
    return {"constant_rad": float(np.angle(ref)), "az": (i + c.rows.start, az), "rg": (j + c.cols.start, rg),
            "az_ramp_rad": float(np.ptp(np.polyval(np.polyfit(i, az, 1), i))),
            "rg_ramp_rad": float(np.ptp(np.polyval(np.polyfit(j, rg, 1), j))),
            "drift_rad": float(max(np.ptp(az), np.ptp(rg))), "noise_rad": float(np.std(flat[good]))}


# ----------------------------------------------------------------------------- step 5: points
def _width(cut: np.ndarray, up: int) -> tuple[float, float]:
    """-3 dB width [samples before oversampling] and highest sidelobe [dB] of an oversampled cut."""
    p = np.abs(cut) ** 2
    k = int(np.argmax(p))
    half = p[k] / 2
    left, right = k, k
    while left > 0 and p[left] > half:
        left -= 1
    while right < p.size - 1 and p[right] > half:
        right += 1
    lo = left + (half - p[left]) / max(p[left + 1] - p[left], 1e-30) if left < k else left
    hi = right - (half - p[right]) / max(p[right - 1] - p[right], 1e-30) if right > k else right
    a, b = k, k                                                    # down to the first minimum on each side
    while a > 0 and p[a - 1] < p[a]:
        a -= 1
    while b < p.size - 1 and p[b + 1] < p[b]:
        b += 1
    side = max(p[:a].max(initial=0), p[b + 1:].max(initial=0))
    return (hi - lo) / up, 10 * np.log10(side / p[k] + 1e-30)


def _oversample(x: np.ndarray, up: int) -> np.ndarray:
    n = x.size
    X, out = np.fft.fft(x), np.zeros(n * up, complex)
    out[:n // 2], out[-(n // 2):] = X[:n // 2], X[-(n // 2):]
    return np.fft.ifft(out) * up


def expected_width(spectrum: np.ndarray, up: int = 16) -> float:
    """-3 dB width [samples] of a perfect point, for an image with this mean power spectrum: the wider
    and flatter the band, the thinner the point. A wider measured point means a phase error."""
    amp = np.fft.ifftshift(np.sqrt(spectrum))
    big = np.zeros(amp.size * up)
    big[:amp.size // 2], big[-(amp.size // 2):] = amp[:amp.size // 2], amp[-(amp.size // 2):]
    return _width(np.fft.fftshift(np.fft.ifft(big)), up)[0]


def measure_points(ours, esa, m: Mapping, c: Comparison, fdc_cycles, n: int = 6, half: int = 32, up: int = 16) -> list[dict]:
    """The brightest isolated points, in both images: widths in azimuth and range [our pixels], sidelobes.
    On a real scene they are buildings, ships or metallic structures, not perfect points: the *ratio*
    between the two images is what counts."""
    from scipy.ndimage import uniform_filter
    around = uniform_filter(c.power_esa, 9)
    score = c.power_esa / (around + 0.05 * c.power_esa.mean())            # stands out of its surroundings
    score = np.where(c.power_esa > 10 * np.median(c.power_esa), score * np.sqrt(c.power_esa), 0)
    out = []
    while len(out) < n and score.max() > 0:
        a, b = np.unravel_index(np.argmax(score), score.shape)
        score[max(0, a - 12):a + 13, max(0, b - 12):b + 13] = 0
        i, j = c.rows.start + a * LOOKS, c.cols.start + b * LOOKS
        w = np.abs(np.asarray(ours[max(0, i):i + LOOKS, max(0, j):j + LOOKS]))
        u, v = np.unravel_index(np.argmax(w), w.shape)
        i, j = i + u, j + v
        if min(i, j) < half or i + half > ours.shape[0] or j + half > ours.shape[1]:
            continue
        f = float(fdc_cycles[j])
        x = np.asarray(ours[i - half:i + half, j - half:j + half])
        y = esa_on_our_grid(esa, m, i - half, j - half, 2 * half, 2 * half, f)
        ramp = np.exp(-2j * np.pi * f * np.arange(2 * half))
        pt = {"i": int(i), "j": int(j), "ours": x, "esa": y}
        for key, z in (("ours", x), ("esa", y)):
            r, s = np.unravel_index(np.argmax(np.abs(z[half - 4:half + 5, half - 4:half + 5])), (9, 9))
            az, rg = _oversample(z[:, s + half - 4] * ramp, up), _oversample(z[r + half - 4], up)
            pt[key + "_az"], pt[key + "_rg"] = az, rg
            pt[key + "_az_width"], pt[key + "_az_side_db"] = _width(az, up)
            pt[key + "_rg_width"], pt[key + "_rg_side_db"] = _width(rg, up)
        out.append(pt)
    return out


def doppler_centroid(ours: np.ndarray, n_blocks: int = 16) -> np.ndarray:
    """Doppler centroid of the image itself, for each column, in cycles per line (-0.5 .. 0.5)."""
    from ..stripmap.doppler import accc, fit_doppler
    k = ours.shape[1]
    i0 = max(0, ours.shape[0] // 2 - 2048)
    n_blocks = max(1, min(n_blocks, k // 64))
    cols, f = accc(np.asarray(ours[i0:i0 + 4096]), 1.0, n_blocks)
    f = f[0] + (f - f[0] + 0.5) % 1 - 0.5
    return fit_doppler(cols, f, k, degree=1)[0]
