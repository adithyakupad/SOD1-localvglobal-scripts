from __future__ import annotations

from pathlib import Path
import pandas as pd

DELTA_TABLE = Path("fpocket_out/delta_table.csv")

FOLDX_TABLE = Path("foldx_out/foldx_summary.csv") 
ALL_POCKETS_DELTAS = Path("fpocket_out/all_pockets_delta.csv")

OUT_RANKS = Path("fpocket_out/rank_order_comparison.csv")
OUT_ROBUST = Path("fpocket_out/target_pocket_robustness.csv")


def _require(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context}: missing columns {missing}")


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _to_numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def _rank_desc(series: pd.Series) -> pd.Series:
    # rank 1 = largest value
    return series.rank(ascending=False, method="min")


def build_rank_order(delta_df: pd.DataFrame, foldx_df: pd.DataFrame | None) -> pd.DataFrame:
    _require(delta_df, ["Mutant", "DeltaVolume"], "delta_table.csv")
    _to_numeric(delta_df, ["DeltaVolume"])

    out = pd.DataFrame({"Mutant": delta_df["Mutant"].astype(str)})
    out["AbsDeltaVolume"] = delta_df["DeltaVolume"].abs()
    out["Rank_AbsDeltaVolume"] = _rank_desc(out["AbsDeltaVolume"])

    if foldx_df is not None:
        mut_col = _find_col(foldx_df, ["Mutant", "Variant", "Structure"])
        ddg_col = _find_col(foldx_df, ["DeltaDeltaG", "ddG", "ΔΔG", "Delta_Delta_G"])
        if mut_col and ddg_col:
            foldx_tmp = foldx_df[[mut_col, ddg_col]].copy()
            foldx_tmp.columns = ["Mutant", "DeltaDeltaG"]
            foldx_tmp["Mutant"] = foldx_tmp["Mutant"].astype(str)
            _to_numeric(foldx_tmp, ["DeltaDeltaG"])

            out = out.merge(foldx_tmp, on="Mutant", how="left")
            out["AbsDeltaDeltaG"] = out["DeltaDeltaG"].abs()
            out["Rank_AbsDeltaDeltaG"] = _rank_desc(out["AbsDeltaDeltaG"])
        else:
            pass
    sort_cols = ["Rank_AbsDeltaVolume"]
    if "Rank_AbsDeltaDeltaG" in out.columns:
        sort_cols.append("Rank_AbsDeltaDeltaG")
    out = out.sort_values(sort_cols).reset_index(drop=True)
    return out


def build_target_robustness(delta_df: pd.DataFrame, all_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each Mutant, compare the mutation-proximal pocket (from delta_table.csv)
    to all pockets in that mutant (from all_pockets_delta.csv).
    Produces ranks + percentile extremeness.
    """
    _require(delta_df, ["Mutant", "PocketID_mut", "DeltaVolume"], "delta_table.csv")
    _require(all_df, ["Mutant", "PocketID", "DeltaVolume"], "all_pockets_delta.csv")

    delta_df = delta_df.copy()
    all_df = all_df.copy()

    delta_df["Mutant"] = delta_df["Mutant"].astype(str)
    all_df["Mutant"] = all_df["Mutant"].astype(str)

    # Normalize pocket ID types
    delta_df["TargetPocket"] = pd.to_numeric(delta_df["PocketID_mut"], errors="coerce")
    all_df["PocketID"] = pd.to_numeric(all_df["PocketID"], errors="coerce")

    _to_numeric(delta_df, ["DeltaVolume"])
    _to_numeric(all_df, ["DeltaVolume", "PercentDeltaVolume", "DeltaScore"])

    rows = []
    for mut in sorted(delta_df["Mutant"].unique()):
        target_row = delta_df[delta_df["Mutant"] == mut].iloc[0]
        target_pocket = target_row["TargetPocket"]

        pool = all_df[all_df["Mutant"] == mut].copy()
        pool = pool.dropna(subset=["PocketID", "DeltaVolume"])
        if pool.empty or pd.isna(target_pocket):
            continue

        target_pool = pool[pool["PocketID"] == target_pocket]
        if target_pool.empty:
            continue
        target_delta_vol = float(target_pool["DeltaVolume"].iloc[0])

        pool["AbsDeltaVolume"] = pool["DeltaVolume"].abs()
        pool["Rank_AbsDeltaVolume"] = pool["AbsDeltaVolume"].rank(ascending=False, method="min")
        target_rank_abs = float(pool.loc[pool["PocketID"] == target_pocket, "Rank_AbsDeltaVolume"].iloc[0])

        target_abs = abs(target_delta_vol)
        percentile_extreme = float((pool["AbsDeltaVolume"] <= target_abs).mean())

        out_row = {
            "Mutant": mut,
            "TargetPocket": int(target_pocket),
            "TargetDeltaVolume": target_delta_vol,
            "AbsDeltaVolume": target_abs,
            "Rank_AbsDeltaVolume": target_rank_abs,
            "Percentile_Extreme_AbsDeltaVolume": percentile_extreme,
        }

        if "PercentDeltaVolume" in pool.columns and pool["PercentDeltaVolume"].notna().any():
            pool["AbsPercentDeltaVolume"] = pool["PercentDeltaVolume"].abs()
            pool["Rank_AbsPercentDeltaVolume"] = pool["AbsPercentDeltaVolume"].rank(ascending=False, method="min")
            target_pdv = float(pool.loc[pool["PocketID"] == target_pocket, "PercentDeltaVolume"].iloc[0])
            target_apdv = abs(target_pdv)
            target_rank_apdv = float(pool.loc[pool["PocketID"] == target_pocket, "Rank_AbsPercentDeltaVolume"].iloc[0])
            percentile_extreme_apdv = float((pool["AbsPercentDeltaVolume"] <= target_apdv).mean())

            out_row.update({
                "AbsPercentDeltaVolume": target_apdv,
                "Rank_AbsPercentDeltaVolume": target_rank_apdv,
                "Percentile_Extreme_AbsPercentDeltaVolume": percentile_extreme_apdv,
            })

        if "DeltaScore" in pool.columns and pool["DeltaScore"].notna().any():
            pool["AbsDeltaScore"] = pool["DeltaScore"].abs()
            pool["Rank_AbsDeltaScore"] = pool["AbsDeltaScore"].rank(ascending=False, method="min")
            target_ds = float(pool.loc[pool["PocketID"] == target_pocket, "DeltaScore"].iloc[0])
            target_ads = abs(target_ds)
            target_rank_ads = float(pool.loc[pool["PocketID"] == target_pocket, "Rank_AbsDeltaScore"].iloc[0])
            percentile_extreme_ads = float((pool["AbsDeltaScore"] <= target_ads).mean())

            out_row.update({
                "AbsDeltaScore": target_ads,
                "Rank_AbsDeltaScore": target_rank_ads,
                "Percentile_Extreme_AbsDeltaScore": percentile_extreme_ads,
            })

        rows.append(out_row)

    return pd.DataFrame(rows)

def main() -> None:
    if not DELTA_TABLE.exists():
        raise SystemExit(f"Missing required input: {DELTA_TABLE}")

    delta_df = pd.read_csv(DELTA_TABLE)

    foldx_df = None
    if FOLDX_TABLE.exists():
        foldx_df = pd.read_csv(FOLDX_TABLE)

    ranks = build_rank_order(delta_df, foldx_df)
    OUT_RANKS.parent.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(OUT_RANKS, index=False)
    print(ranks.to_string(index=False))
    print(f"\nWrote {OUT_RANKS}")

    if ALL_POCKETS_DELTAS.exists():
        all_df = pd.read_csv(ALL_POCKETS_DELTAS)
        robust = build_target_robustness(delta_df, all_df)
        OUT_ROBUST.parent.mkdir(parents=True, exist_ok=True)
        robust.to_csv(OUT_ROBUST, index=False)
        print("\n" + robust.to_string(index=False))
        print(f"\nWrote {OUT_ROBUST}")
    else:
        print(f"\nSkipping robustness table (missing {ALL_POCKETS_DELTAS}).")
if __name__ == "__main__":
    main()