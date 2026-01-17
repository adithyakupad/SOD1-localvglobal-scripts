from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
import pandas as pd

CASES = [
    {
        "name": "WT",
        "pdb": Path("pdb_clean/cleaned_1HL5_WT.pdb"),
        "out_dir": Path("fpocket_out/cleaned_1HL5_WT_out"),
        "chain": "A",
        "resnums_for_reference": {"A4V": 4, "G93A": 93, "H46R": 46},
    },
    {"name": "A4V", "pdb": Path("pdb_clean/cleaned_2C9V_A4V.pdb"), "out_dir": Path("fpocket_out/cleaned_2C9V_A4V_out"), "chain": "A", "mut_resnum": 4},
    {"name": "G93A", "pdb": Path("pdb_clean/cleaned_1UXM_G93A.pdb"), "out_dir": Path("fpocket_out/cleaned_1UXM_G93A_out"), "chain": "A", "mut_resnum": 93},
    {"name": "H46R", "pdb": Path("pdb_clean/cleaned_1PU0_H46R.pdb"), "out_dir": Path("fpocket_out/cleaned_1PU0_H46R_out"), "chain": "A", "mut_resnum": 46},
]

VOLUME_KEYS = ["Volume", "Pocket volume", "Volume (A^3)", "Volume (A3)"]
SCORE_KEYS = ["Score", "Pocket score"]
DRUGGABILITY_KEYS = ["Druggability score", "Druggability", "Druggability Score"]

OUT_CSV = Path("fpocket_out/mutation_pocket_summary.csv")

FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def iter_pdb_atoms(pdb_path: Path):
    """Yield (chain, resseq, atom_name, x, y, z) from ATOM/HETATM lines."""
    with pdb_path.open() as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            try:
                chain = line[21].strip()
                resseq = int(line[22:26])
                atom_name = line[12:16].strip()
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            yield chain, resseq, atom_name, x, y, z


def ca_coord(pdb_path: Path, chain_id: str, resnum: int):
    """Return (x,y,z) for the Cα atom of a residue, or None if missing."""
    for c, r, atom_name, x, y, z in iter_pdb_atoms(pdb_path):
        if c == chain_id and r == resnum and atom_name == "CA":
            return (x, y, z)
    return None


def min_distance_point_to_points(p, coords):
    """Distance from point p to nearest point in coords."""
    px, py, pz = p
    best = float("inf")
    for x, y, z in coords:
        d2 = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2
        if d2 < best:
            best = d2
    return math.sqrt(best) if best < float("inf") else float("inf")

def find_info_file(out_dir: Path) -> Path:
    files = sorted(out_dir.glob("*_info.txt"))
    if not files:
        raise FileNotFoundError(f"No *_info.txt found in {out_dir}")
    if len(files) > 1:
        return files[0]
    return files[0]


def parse_info_file(info_path: Path):
    """Return dict: pocket_id -> dict(field -> value_str)."""
    pockets = {}
    current = None
    for raw in info_path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^Pocket\s+(\d+)\s*:", line, re.IGNORECASE)
        if m:
            current = int(m.group(1))
            pockets[current] = {}
            continue
        if current is None or ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        pockets[current][k] = v
    return pockets


def get_float_field(fields: dict, candidates):
    lower_map = {k.lower(): k for k in fields.keys()}
    for cand in candidates:
        key = lower_map.get(cand.lower())
        if not key:
            continue
        m = FLOAT_RE.search(fields[key])
        if m:
            return float(m.group(0))
    return None


def pocket_atom_file(out_dir: Path, pocket_id: int) -> Path:
    return out_dir / "pockets" / f"pocket{pocket_id}_atm.pdb"


def parse_pocket_coords(pocket_pdb: Path):
    coords = []
    with pocket_pdb.open() as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            coords.append((x, y, z))
    return coords


@dataclass
class FpocketCache:
    out_dir: Path
    info_path: Path
    pockets: dict
    pocket_coords: dict

    @classmethod
    def load(cls, out_dir: Path):
        info_path = find_info_file(out_dir)
        pockets = parse_info_file(info_path)
        pocket_coords = {}
        for pid in sorted(pockets.keys()):
            pfile = pocket_atom_file(out_dir, pid)
            if pfile.exists():
                coords = parse_pocket_coords(pfile)
                if coords:
                    pocket_coords[pid] = coords
        if not pocket_coords:
            raise RuntimeError(f"No pocket*_atm.pdb coords found in {out_dir}/pockets/")
        return cls(out_dir=out_dir, info_path=info_path, pockets=pockets, pocket_coords=pocket_coords)

    def nearest_pocket_to_point(self, point):
        best_id, best_dist = None, float("inf")
        for pid, coords in self.pocket_coords.items():
            d = min_distance_point_to_points(point, coords)
            if d < best_dist:
                best_dist, best_id = d, pid
        return best_id, best_dist


def summarize_structure(name: str, cache: FpocketCache, point, structure_label: str):
    pid, dist = cache.nearest_pocket_to_point(point)
    fields = cache.pockets.get(pid, {})
    return {
        "Structure": structure_label,
        "PocketID": pid,
        "MinDist_Ang": dist,
        "Volume": get_float_field(fields, VOLUME_KEYS),
        "Score": get_float_field(fields, SCORE_KEYS),
        "Druggability": get_float_field(fields, DRUGGABILITY_KEYS),
        "InfoFile": cache.info_path.name,
    }


def main():
    wt_case = next(c for c in CASES if c["name"] == "WT")
    wt_cache = FpocketCache.load(wt_case["out_dir"])

    rows = []

    for case in CASES:
        if case["name"] == "WT":
            continue

        mut_point = ca_coord(case["pdb"], case["chain"], case["mut_resnum"])
        if mut_point is None:
            raise RuntimeError(f"{case['name']}: missing CA at {case['chain']}:{case['mut_resnum']}")

        mut_cache = FpocketCache.load(case["out_dir"])
        rows.append(summarize_structure(case["name"], mut_cache, mut_point, structure_label=case["name"]))

        wt_res = wt_case["resnums_for_reference"][case["name"]]
        wt_point = ca_coord(wt_case["pdb"], wt_case["chain"], wt_res)
        if wt_point is None:
            raise RuntimeError(f"WT: missing CA at {wt_case['chain']}:{wt_res}")

        rows.append(summarize_structure("WT", wt_cache, wt_point, structure_label=f"WT_ref_for_{case['name']}"))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
