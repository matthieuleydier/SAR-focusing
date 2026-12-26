"""Where things live on disk.

    <workspace>/                    the folder you run `sarfocus` from (or $SARFOCUS_HOME, or --workspace)
        data/                       downloaded products (*.SAFE) + search.json (last search)
        outputs/<product>/          everything made from one product:
            figures/                one PNG per step (pedagogic plots)
            raw_<pol>_<first>_<count>.npz   decoded echoes (`sarfocus decode`)
            slc_<pol>.npz           focused SLC + metadata (`sarfocus focus`), see sarfocus.slc.SLC
        outputs/interferograms/<date>_<date>_<pol>.../   one folder per pair (`sarfocus ifg`): viewer, figures, ifg.npz
        outputs/search/             maps and timeline of the last search
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Workspace:
    root: Path

    @classmethod
    def default(cls, root=None) -> "Workspace":
        return cls(Path(root or os.environ.get("SARFOCUS_HOME") or Path.cwd()).expanduser().resolve())

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def search_file(self) -> Path:
        return self.data / "search.json"

    def products(self) -> list[Path]:
        return sorted(p for p in self.data.glob("*.SAFE") if p.is_dir())

    def raw_products(self) -> list[Path]:
        """The ones we can decode and focus: Level-0 only (data/ can also hold ESA's SLCs)."""
        return [p for p in self.products() if not any(k in p.name for k in ("_SLC_", "_GRD", "_OCN_"))]

    def safe_for(self, name: str) -> Path | None:
        """The downloaded .SAFE of a catalogue product, if any. The folder inside the zip
        can differ from the catalogue name in its last field (the 4-character product id),
        so match on everything before it too."""
        stem = name.removesuffix(".SAFE").removesuffix(".zip")
        exact = self.data / (stem + ".SAFE")
        if exact.is_dir():
            return exact
        key = stem.rsplit("_", 1)[0] if stem.count("_") >= 8 else stem
        cand = [q for q in self.products() if q.name.removesuffix(".SAFE").rsplit("_", 1)[0] == key]
        return cand[0] if len(cand) == 1 else None

    def output_dir(self, safe) -> Path:
        d = self.outputs / Path(safe).name.removesuffix(".SAFE")
        (d / "figures").mkdir(parents=True, exist_ok=True)
        return d

    def pair_dir(self, a: str, b: str, pol: str) -> Path:
        """Where the interferogram of two products goes. Their names are long: satellite, date and the last field are enough."""
        def short(name):
            p = name.removesuffix(".SAFE").split("_")
            days = [q for q in p if len(q) == 15 and q[8] == "T" and q[:8].isdigit()]
            return "_".join([p[0], days[0], p[-1]]) if days else name.removeprefix("S1X_")
        return self.outputs / "interferograms" / f"{short(a)}__{short(b)}__{pol}"

    def find_product(self, ref: str | None = None) -> Path:
        """A .SAFE from: nothing (the only / newest one in data/), a path, a product name,
        or the index of a product in the last search (as printed by `sarfocus search`)."""
        if ref is None:
            found = self.raw_products()
            if not found:
                raise FileNotFoundError(f"no .SAFE folder in {self.data}: `sarfocus search` then "
                                        "`sarfocus download N`, or try `sarfocus demo`")
            return max(found, key=lambda p: p.stat().st_mtime)
        p = Path(ref).expanduser()
        if p.exists():
            return p.resolve()
        if ref.isdigit() and self.search_file.exists():
            from .catalog import load_results
            products, *_ = load_results(self.search_file)
            if int(ref) >= len(products):
                raise FileNotFoundError(f"the last search has {len(products)} products, no #{ref}")
            name = products[int(ref)].name
            found = self.safe_for(name)
            if found is not None:
                return found
            raise FileNotFoundError(f"#{ref} ({name}) is not in {self.data} yet: download it first")
        cand = [q for q in self.products() if ref.removesuffix(".SAFE") in q.name]
        if len(cand) == 1:
            return cand[0]
        raise FileNotFoundError(f"cannot find product {ref!r} (in {self.data}: "
                                f"{[q.name for q in self.products()] or 'nothing'})")
