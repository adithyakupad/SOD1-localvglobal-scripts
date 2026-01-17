from __future__ import annotations

from pathlib import Path
import pandas as pd

IN_CSV = Path("fpocket_out/delta_table.csv")
OUT_CSV = Path("fpocket_out/percent_delta_table.csv")


def _require(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context}: missing columns {missing}")


def _to_numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def _safe_percent(delta: pd.Series, base: pd.Series) -> pd.Series:
    # Returns percent change; NaN when base is 0 or NaN
    base_num = pd.to_numeric(base, errors="coerce")
    delta_num = pd.to_numeric(delta, errors="coerce")
    denom_ok = base_num.notna() & (base_num != 0)
    out = pd.Series(pd.NA, index=base.index, dtype="float64")
    out.loc[denom_ok] = 100.0 * (delta_num.loc[denom_ok] / base_num.loc[denom_ok])
    return out


def main() -> None:
    if not IN_CSV.exists():
        raise SystemExit(f"Missing input file: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    _require(df, ["Mutant", "Volume_wt", "DeltaVolume"], "delta_table.csv")

    # Ensure numerics
    _to_numeric(
        df,
        [
            "Volume_wt", "DeltaVolume",
            "Score_wt", "DeltaScore",
            "Druggability_wt", "DeltaDruggability",
        ],
    )

    df["PercentDeltaVolume"] = _safe_percent(df["DeltaVolume"], df["Volume_wt"])

    if "DeltaScore" in df.columns and "Score_wt" in df.columns:
        df["PercentDeltaScore"] = _safe_percent(df["DeltaScore"], df["Score_wt"])

    if "DeltaDruggability" in df.columns and "Druggability_wt" in df.columns:
        df["PercentDeltaDruggability"] = _safe_percent(df["DeltaDruggability"], df["Druggability_wt"])

    # Output columns (keep the original core + add percent columns)
    out_cols = [
        "Mutant",
        "PocketID_wt", "Volume_wt", "Score_wt", "Druggability_wt",
        "PocketID_mut", "Volume_mut", "Score_mut", "Druggability_mut",
        "DeltaVolume",
    ]
    for c in ["DeltaScore", "DeltaDruggability"]:
        if c in df.columns:
            out_cols.append(c)

    for c in ["PercentDeltaVolume", "PercentDeltaScore", "PercentDeltaDruggability"]:
        if c in df.columns:
            out_cols.append(c)

    # Ensure any missing expected cols become NA rather than KeyError
    for c in out_cols:
        if c not in df.columns:
            df[c] = pd.NA

    out = df[out_cols].copy()

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    print(out.to_string(index=False))
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
