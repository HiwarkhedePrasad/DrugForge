"""Redocking validation: dock the co-crystallized ligand back into its own protein
and compare the Vina pose against the crystal pose (RMSD).

Usage:
    python scripts/redock_validate.py --pdb 4RVI
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import interactions
from tools.docking_tools import DATA_DIR, dock, extract_cocrystal_ligand, fetch_pdb


def rmsd(predicted: list[tuple[float, float, float]], reference: list[tuple[float, float, float]]) -> float:
    """Coordinate RMSD between two ordered atom lists (symmetry-unaware)."""
    if len(predicted) != len(reference):
        raise ValueError(f"atom count mismatch: {len(predicted)} vs {len(reference)}")
    if not predicted:
        raise ValueError("empty atom list")
    n = len(predicted)
    s = sum((p[i] - r[i]) ** 2 for p, r in zip(predicted, reference) for i in range(3))
    return math.sqrt(s / n)


def element_matched_rmsd(pose_atoms: list[dict], crystal_atoms: list[dict]) -> float:
    """Greedy per-element nearest-neighbor matching RMSD (handles atom reordering, ignores symmetry)."""
    from collections import defaultdict

    pose_by_elem = defaultdict(list)
    crystal_by_elem = defaultdict(list)
    for a in pose_atoms:
        pose_by_elem[a["elem"]].append(a["coords"])
    for a in crystal_atoms:
        crystal_by_elem[a["elem"]].append(a["coords"])

    total = 0.0
    count = 0
    for elem in pose_by_elem:
        ps = pose_by_elem[elem]
        cs = crystal_by_elem.get(elem, [])
        n = min(len(ps), len(cs))
        if n < len(ps):
            print(f"  (note: {elem} count mismatch {len(ps)} vs {len(cs)} - matching {n})")
        for p in ps[:n]:
            best = min(_dist(p, c) for c in cs)
            total += best * best
            count += 1
    if count == 0:
        raise ValueError("no atoms to compare")
    return math.sqrt(total / count)


def _dist(a, b) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


KNOWN_LIGANDS = {
    # curated canonical SMILES for cases where PDB bond-order inference is unreliable
    "5HU1": "Fc1ccc(nc1)C(=O)Nc1ccc(c(c1)C1(C)N=C(N)N(S(=O)(=O)C1)C)F",  # verubecestat
}


def _dedupe_crystal_copies(crystal_pdb: Path) -> tuple[list[dict], list[int]]:
    """Parse crystal ligand heavy atoms; if the PDB holds multiple identical ligand
    copies (common with multi-chain asymmetric units), keep only the first copy.
    Returns (heavy_atom_dicts, rdkit_atom_indices_of_chosen_copy)."""
    from collections import Counter

    from rdkit import Chem

    all_atoms = interactions.parse_pdb_atoms(crystal_pdb.read_text())
    heavy = [a for a in all_atoms if a["elem"] != "H"]
    mol = Chem.MolFromPDBFile(str(crystal_pdb), removeHs=True)
    if mol is None:
        return heavy, list(range(len(heavy)))
    frags = list(Chem.GetMolFrags(mol, asMols=False))
    if len(frags) <= 1:
        return heavy, list(range(len(heavy)))
    by_sig: dict[tuple, list[int]] = {}
    for frag in frags:
        sig = tuple(sorted(Counter(mol.GetAtomWithIdx(i).GetSymbol() for i in frag).items()))
        by_sig.setdefault(sig, frag)
    chosen = max(by_sig.values(), key=len)
    if len(by_sig) > 1 or len(frags) > len(chosen) * 2:
        print(f"  (note: {len(frags)} crystal fragments; using the largest unique copy, {len(chosen)} atoms)")
    else:
        print(f"  (note: {len(frags)} identical crystal ligand copies; using one)")
    return heavy, chosen


def main(pdb_id: str):
    print(f"=== Redocking validation for {pdb_id} ===")
    fetch_pdb(pdb_id)
    crystal_pdb = extract_cocrystal_ligand(DATA_DIR / f"{pdb_id}.pdb")
    if crystal_pdb is None:
        print(f"no co-crystallized ligand found in {pdb_id} - cannot validate")
        return

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    crystal_atoms, chosen_indices = _dedupe_crystal_copies(crystal_pdb)
    crystal_atoms = [a for i, a in enumerate(crystal_atoms) if i in set(chosen_indices)]

    if pdb_id in KNOWN_LIGANDS:
        smiles = KNOWN_LIGANDS[pdb_id]
        print(f"crystal ligand (curated SMILES for {pdb_id}): {smiles}")
    else:
        mol = Chem.MolFromPDBFile(str(crystal_pdb), removeHs=True)
        if mol is None:
            print(f"could not parse crystal ligand {crystal_pdb}")
            return
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolFragmentToSmiles(mol, chosen_indices)))
        print(f"crystal ligand (inferred from PDB): {smiles}")
    print(f"docking ligand: {smiles} (MW {Descriptors.MolWt(Chem.MolFromSmiles(smiles)):.1f})")

    result = dock(smiles, pdb_id, exhaustiveness=32)
    print(f"docked affinity: {result['affinity_kcal_mol']:.2f} kcal/mol")

    best_pose = interactions.pdbqt_to_pdb(Path(result["pose_pdbqt"]).read_text())
    pose_atoms = [a for a in interactions.parse_pdb_atoms(best_pose) if a["elem"] != "H"]
    try:
        score = element_matched_rmsd(pose_atoms, crystal_atoms)
        print(f"element-matched RMSD vs crystal pose: {score:.2f} A")
        verdict = "GOOD pose reproduction (RMSD < 2.0 A)" if score < 2.0 else "ACCEPTABLE (2.0-4.0 A)" if score < 4.0 else "POOR - do not trust generated poses"
        print(f"-> {verdict}  (greedy per-element matching, symmetry-unaware approximation)")
    except ValueError as e:
        print(f"RMSD skipped: {e}")

    try:
        raw = rmsd([a["coords"] for a in pose_atoms], [a["coords"] for a in crystal_atoms])
        print(f"raw ordered heavy-atom RMSD (indicative only): {raw:.2f} A")
    except ValueError as e:
        print(f"raw RMSD skipped: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Redock the co-crystallized ligand and compare poses (RMSD)")
    ap.add_argument("--pdb", default="5HU1", help="PDB with co-crystallized small-molecule inhibitor (5HU1 = BACE1 + verubecestat)")
    args = ap.parse_args()
    main(args.pdb)
