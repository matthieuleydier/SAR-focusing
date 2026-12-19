"""Where things live on disk.

    <workspace>/                    the folder you run `sarfocus` from (or $SARFOCUS_HOME, or --workspace)
        data/                       downloaded products (*.SAFE) + search.json (last search)
        outputs/<product>/          everything made from one product:
            figures/                one PNG per step (pedagogic plots)
            raw_<pol>_<first>_<count>.npz   decoded echoes (`sarfocus decode`)
            slc_<pol>.npz           focused SLC + metadata (`sarfocus focus`), see sarfocus.slc.SLC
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

    def output_dir(self, safe) -> Path:
        d = self.outputs / Path(safe).name.removesuffix(".SAFE")
        (d / "figures").mkdir(parents=True, exist_ok=True)
        return d

    def find_product(self, ref: str | None = None) -> Path:
        """A .SAFE from: nothing (the only / newest one in data/), a path, a product name,
        or the index of a product in the last search (as printed by `sarfocus search`)."""
        if ref is None:
            found = self.products()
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
            name = products[int(ref)].name
            p = self.data / (name.removesuffix(".SAFE") + ".SAFE")
            if p.exists():
                return p
            raise FileNotFoundError(f"#{ref} ({name}) is not downloaded yet: `sarfocus download {ref}`")
        cand = [q for q in self.products() if ref.removesuffix(".SAFE") in q.name]
        if len(cand) == 1:
            return cand[0]
        raise FileNotFoundError(f"cannot find product {ref!r} (in {self.data}: "
                                f"{[q.name for q in self.products()] or 'nothing'})")
