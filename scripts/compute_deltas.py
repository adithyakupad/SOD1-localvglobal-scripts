from __future__ import annotations

from pathlib import Path
import pandas as pd

INFILE = Path("fpocket_out/mutation_pocket_summary.csv")
OUTFILE = Path("fpocket_out/delta_table.csv")

df = pd.read_csv(INFILE)

is_wt = df["Structure"].str.startswith("WT_ref_for_")
mut = df.loc[~is_wt].assign(Mutant=df["Structure"])
wt = df.loc[is_wt].assign(Mutant=df["Structure"].str.replace("WT_ref_for_", "", regex=False))

merged = (
    mut.merge(wt, on="Mutant", suffixes=("_mut", "_wt"), how="inner")
    .assign(
        DeltaVolume=lambda x: x["Volume_mut"] - x["Volume_wt"],
        DeltaScore=lambda x: x["Score_mut"] - x["Score_wt"],
        DeltaDruggability=lambda x: x["Druggability_mut"] - x["Druggability_wt"],
    )
)

cols = [
    "Mutant",
    "PocketID_wt", "Volume_wt", "Score_wt", "Druggability_wt",
    "PocketID_mut", "Volume_mut", "Score_mut", "Druggability_mut",
    "DeltaVolume", "DeltaScore", "DeltaDruggability",
]

out = merged.loc[:, cols]
out.to_csv(OUTFILE, index=False)

print(out.to_string(index=False))
print(f"\nWrote {OUTFILE}")
