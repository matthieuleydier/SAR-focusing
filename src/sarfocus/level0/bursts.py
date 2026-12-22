"""Cutting an acquisition into bursts.

In Stripmap every echo looks at the same swath. In IW, EW and WV the radar jumps
from one beam to another, and the packets of all the beams follow each other in
the same file:

    IW:  [IW1 ~1400 echoes][IW2 ~1500][IW3 ~1400][IW1 ~1400] ...      one "burst" each
    WV:  [WV1 vignette] ... 100 km ... [WV2 vignette] ...

Every header says which beam it belongs to (`swath_number`), so a burst is simply
a run of consecutive echoes with the same swath number and no gap in time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..modes import MODES, mode_of
from .packets import is_echo

# Swath numbers of IW are well known; for the other modes we use the order in range.
SWATH_NUMBERS = {10: "IW1", 11: "IW2", 12: "IW3"}


@dataclass
class Burst:
    swath: str              # "IW1", "EW3", "WV2", ...
    number: int             # 0, 1, 2... within this sub-swath
    packets: np.ndarray     # packet indices in the file (echoes only)
    t_start: float          # time of the first and last echo [GPS s]
    t_stop: float
    pri: float

    @property
    def n_echoes(self) -> int:
        return self.packets.size

    @property
    def t_mid(self) -> float:
        return (self.t_start + self.t_stop) / 2

    def __repr__(self):
        return f"{self.swath}#{self.number} ({self.n_echoes} echoes, {self.t_stop - self.t_start:.2f} s)"


def swath_names(headers: dict) -> dict[int, str]:
    """swath_number -> name. Sub-swaths are numbered from near to far range."""
    mode = mode_of(headers)
    echo = is_echo(headers)
    nums = np.unique(headers["swath_number"][echo])
    if mode == "SM":
        return {int(n): "SM" for n in nums}
    if mode == "IW" and all(int(n) in SWATH_NUMBERS for n in nums):
        return {int(n): SWATH_NUMBERS[int(n)] for n in nums}
    near = [np.median(headers["near_range_m"][echo & (headers["swath_number"] == n)]) for n in nums]
    if mode == "WV" and nums.size == 1:      # a slice with one vignette: near or far beam?
        return {int(nums[0]): "WV1" if near[0] < 810e3 else "WV2"}
    return {int(nums[k]): f"{mode}{i + 1}" for i, k in enumerate(np.argsort(near))}


def find_bursts(headers: dict, min_echoes: int = 64, max_gap_s: float = 0.05) -> list[Burst]:
    """All the bursts (or vignettes) of a file, in time order."""
    idx = np.flatnonzero(is_echo(headers))
    if idx.size == 0:
        return []
    names = swath_names(headers)
    sw, t = headers["swath_number"][idx], headers["time_s"][idx]
    cut = np.flatnonzero((np.diff(sw) != 0) | (np.diff(t) > max_gap_s)) + 1
    count: dict[str, int] = {}
    out = []
    for run in np.split(idx, cut):
        if run.size < min_echoes:
            continue
        name = names[int(headers["swath_number"][run[0]])]
        out.append(Burst(name, count.get(name, 0), run, float(headers["time_s"][run[0]]),
                         float(headers["time_s"][run[-1]]), float(np.median(headers["pri_s"][run]))))
        count[name] = count.get(name, 0) + 1
    return out


def complete_bursts(bursts: list[Burst], fraction: float = 0.8) -> list[Burst]:
    """Drop the bursts cut by the beginning or the end of the product."""
    longest: dict[str, int] = {}
    for b in bursts:
        longest[b.swath] = max(longest.get(b.swath, 0), b.n_echoes)
    return [b for b in bursts if b.n_echoes >= fraction * longest[b.swath]]


def select_bursts(bursts: list[Burst], swaths=None, count: int | None = None) -> list[Burst]:
    """Keep some sub-swaths, and `count` bursts per sub-swath around the middle of the
    acquisition (None = all). Whole cycles are kept so that the sub-swaths line up."""
    names = sorted({b.swath for b in bursts})
    if swaths:
        wanted = [s.upper() for s in swaths]
        unknown = sorted(set(wanted) - set(names))
        if unknown:
            raise ValueError(f"no sub-swath {unknown} here, only {names}")
        names = [n for n in names if n in wanted]
    bursts = complete_bursts([b for b in bursts if b.swath in names])
    if not count or not bursts:
        return bursts
    if count < 0:
        raise ValueError("the number of bursts must be positive")
    # reference sub-swath = the first one; the others: the bursts closest in time
    ref = [b for b in bursts if b.swath == names[0]]
    a = max(0, (len(ref) - count) // 2)
    t_ref = [b.t_mid for b in ref[a:a + count]]
    out = []
    for n in names:
        mine = [b for b in bursts if b.swath == n]
        t = np.array([b.t_mid for b in mine])
        first = int(np.argmin(np.abs(t - t_ref[0])))
        first = max(0, min(first, len(mine) - count))
        out += mine[first:first + count]
    return sorted(out, key=lambda b: b.t_start)


def burst_times(headers: dict, burst: Burst) -> np.ndarray:
    """Precise time of each echo of a burst. The packet time has steps of 15 us
    (2^-16 s): averaging over the burst and counting PRIs is much finer."""
    n = pulse_rows(headers, burst)
    t = headers["time_s"][burst.packets]
    return float(np.mean(t - n * burst.pri)) + n * burst.pri


def pulse_rows(headers: dict, burst: Burst) -> np.ndarray:
    """Row of each echo: the PRI counter tells if a pulse is missing in between."""
    c = headers["pri_count"][burst.packets]
    rows = c - c[0]
    ok = np.all(np.diff(rows) > 0) and rows[-1] < 1.2 * burst.n_echoes
    return rows if ok else np.arange(burst.n_echoes)
