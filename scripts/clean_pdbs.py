from __future__ import annotations

from pathlib import Path
from Bio.PDB import PDBParser, PDBIO, Select

IN_DIR = Path("pdb_clean") 
OUT_DIR = Path("pdb_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEEP_CHAIN = "A"
METAL_ION_RESNAMES = {"CU", "ZN", "FE", "MG", "MN", "CO", "NI", "CA"}
parser = PDBParser(QUIET=True)
io = PDBIO()
class Cleaner(Select):
    def accept_chain(self, chain) -> bool:
        return chain.id == KEEP_CHAIN
    def accept_residue(self, residue) -> int:
        hetflag, _, _ = residue.id
        resname = residue.get_resname().strip().upper()
        # Remove waters
        if resname in {"HOH", "WAT"}:
            return 0
        # Keep standard protein residues
        if hetflag == " ":
            return 1
        if resname in METAL_ION_RESNAMES:
            return 1
        atoms = list(residue.get_atoms())
        if len(atoms) == 1:
            el = (atoms[0].element or "").strip().upper()
            if el in METAL_ION_RESNAMES:
                return 1

        return 0


def clean_one(in_pdb: Path, out_pdb: Path) -> None:
    structure = parser.get_structure(in_pdb.stem, str(in_pdb))
    io.set_structure(structure)
    io.save(str(out_pdb), Cleaner())
    print(f"Cleaned -> {out_pdb}")


def main() -> None:
    mapping = {
        "1HL5.pdb": "cleaned_1HL5_WT.pdb",
        "2C9V.pdb": "cleaned_2C9V_A4V.pdb",
        "1UXM.pdb": "cleaned_1UXM_G93A.pdb",
        "1PU0.pdb": "cleaned_1PU0_H46R.pdb",
    }

    for src, dst in mapping.items():
        src_path = IN_DIR / src
        dst_path = OUT_DIR / dst

        if not src_path.exists():
            raise SystemExit(f"Missing input file: {src_path}")

        # Avoid accidental overwrite of the input file if dirs ever change
        if src_path.resolve() == dst_path.resolve():
            raise SystemExit(f"Refusing to overwrite input file: {src_path}")

        clean_one(src_path, dst_path)
if __name__ == "__main__":
    main()
