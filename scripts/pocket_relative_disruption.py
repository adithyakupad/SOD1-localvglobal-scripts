from __future__ import annotations

from pathlib import Path
import math
import re
import pandas as pd

BASE_DIR = Path("fpocket_out")
SUMMARY_CSV = BASE_DIR / "mutation_pocket_summary.csv"
OUT_CSV = BASE_DIR / "pocket_relative_disruption.csv"

FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

# ---- config: where fpocket outputs live (dirs, not info files) ----
FP_OUT = {
    "WT": BASE_DIR / "cleaned_1HL5_WT_out",
    "A4V": BASE_DIR / "cleaned_2C9V_A4V_out",
    "G93A": BASE_DIR / "cleaned_1UXM_G93A_out",
    "H46R": BASE_DIR / "cleaned_1PU0_H46R_out",
}

VOLUME_KEYS = ["Volume", "Pocket volume", "Volume (A^3)", "Volume (A3)"]


def find_info_file(out_dir: Path) -> Path:
    files = sorted(out_dir.glob("*_info.txt"))
    if not files:
        raise FileNotFoundError(f"No *_info.txt in {out_dir}")
    return files[0]


def parse_info_pockets(info_path: Path) -> dict[int, dict[str, str]]:
    pockets: dict[int, dict[str, str]] = {}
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


def get_float_field(fields: dict[str, str], candidates: list[str]) -> float | None:
    lower_map = {k.lower(): k for k in fields}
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


def pocket_centroid(pocket_pdb: Path) -> tuple[float, float, float] | None:
    xs, ys, zs, n = 0.0, 0.0, 0.0, 0
    with pocket_pdb.open() as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            xs += x; ys += y; zs += z; n += 1
    if n == 0:
        return None
    return (xs / n, ys / n, zs / n)


def dist(a, b) -> float:
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)


def load_pockets(out_dir: Path) -> pd.DataFrame:
    """
    Returns DataFrame with columns: PocketID, Volume, Centroid(x,y,z)
    """
    info_path = find_info_file(out_dir)
    pockets = parse_info_pockets(info_path)

    rows = []
    for pid, fields in pockets.items():
        vol = get_float_field(fields, VOLUME_KEYS)
        pfile = pocket_atom_file(out_dir, pid)
        if vol is None or not pfile.exists():
            continue
        cen = pocket_centroid(pfile)
        if cen is None:
            continue
        rows.append({"PocketID": pid, "Volume": vol, "cx": cen[0], "cy": cen[1], "cz": cen[2]})

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No valid pockets parsed from {out_dir}")
    return df


def match_and_compute_deltas(mut_df: pd.DataFrame, wt_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each mutant pocket, find nearest WT pocket by centroid distance.
    Returns DataFrame with PocketID_mut, PocketID_wt, DeltaVolume, MatchDist.
    """
    wt_centroids = wt_df[["PocketID", "cx", "cy", "cz", "Volume"]].to_records(index=False)

    out_rows = []
    for row in mut_df.to_dict("records"):
        mcen = (row["cx"], row["cy"], row["cz"])

        best = None
        best_d = float("inf")
        for wpid, wx, wy, wz, wvol in wt_centroids:
            d = dist(mcen, (wx, wy, wz))
            if d < best_d:
                best_d = d
                best = (int(wpid), float(wvol))

        wpid, wvol = best
        out_rows.append({
            "PocketID_mut": int(row["PocketID"]),
            "PocketID_wt": wpid,
            "MatchDist_Ang": best_d,
            "DeltaVolume": float(row["Volume"]) - wvol,
        })

    return pd.DataFrame(out_rows)


def main():
    summary = pd.read_csv(SUMMARY_CSV)

    # Build mapping: mutant -> mutation-proximal pocket ID in mutant structure
    target_pockets = (
        summary[~summary["Structure"].str.startswith("WT_ref_for_")]
        .set_index("Structure")["PocketID"]
        .to_dict()
    )

    wt_df = load_pockets(FP_OUT["WT"])
    rows = []

    for mutant in ["A4V", "G93A", "H46R"]:
        mut_df = load_pockets(FP_OUT[mutant])
        deltas = match_and_compute_deltas(mut_df, wt_df)

        target_pid = int(target_pockets[mutant])
        target_row = deltas.loc[deltas["PocketID_mut"] == target_pid]
        if target_row.empty:
            raise RuntimeError(f"{mutant}: target pocket {target_pid} not found in deltas table")

        target_delta = float(target_row["DeltaVolume"].iloc[0])

        # extremeness percentile: fraction with |Δ| >= |target|
        percentile = (deltas["DeltaVolume"].abs() >= abs(target_delta)).mean()

        rows.append({
            "Mutant": mutant,
            "TargetPocket": target_pid,
            "TargetDeltaVolume": target_delta,
            "Percentile_Extreme": float(percentile),
        })

        print(f"\n{mutant}")
        print(deltas.sort_values("DeltaVolume").to_string(index=False))
        print(f"Target pocket extremeness (|Δ| >= target): {percentile:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    print("\nSummary:")
    print(out.to_string(index=False))
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()