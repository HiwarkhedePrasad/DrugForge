import math
import os
import re
import subprocess
import urllib.request
from pathlib import Path

from tools.rdkit_tools import make_3d_mol

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
VINA_BIN = Path(__file__).resolve().parent.parent / "tools" / "bin" / "vina.exe"
VINA_URL = "https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_win.exe"


def ensure_vina() -> str:
    if not VINA_BIN.exists():
        print(f"[docking] Downloading Vina -> {VINA_BIN}")
        VINA_BIN.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(VINA_URL, VINA_BIN)
    return str(VINA_BIN)


def fetch_pdb(pdb_id: str) -> Path:
    """Download a PDB structure from RCSB (cached locally)."""
    pdb_id = pdb_id.upper()
    out = DATA_DIR / f"{pdb_id}.pdb"
    if not out.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        print(f"[docking] Fetching PDB {pdb_id} from RCSB...")
        urllib.request.urlretrieve(url, out)
        if "Protein Data Bank" in out.read_text(errors="ignore")[:300] and out.stat().st_size < 5000:
            raise RuntimeError(f"PDB {pdb_id} not found on RCSB")
    return out


def _first_ligand_cluster(coords: list[tuple[float, float, float]], cutoff: float = 3.0) -> list[tuple[float, float, float]]:
    """Multi-chain PDBs can hold several copies of the ligand (one per protein chain).
    Return the atoms of the FIRST copy only, so the docking box centers on one real
    binding site instead of a midpoint between copies."""
    if not coords:
        return []
    cluster = [coords[0]]
    rest = list(coords[1:])
    while True:
        added = False
        keep = []
        for c in rest:
            if any(math.dist(c, m) < cutoff for m in cluster):
                cluster.append(c)
                added = True
            else:
                keep.append(c)
        rest = keep
        if not added:
            break
    return cluster


def clean_receptor(pdb_path: Path) -> tuple[Path, list[tuple[float, float, float]]]:
    """Keep protein ATOM records, return cleaned file + co-crystalized ligand atom coords (first copy only)."""
    cleaned = DATA_DIR / f"{pdb_path.stem}_clean.pdb"
    lig_atoms = []
    with open(pdb_path, errors="ignore") as f, open(cleaned, "w") as out:
        for line in f:
            if line.startswith("ATOM") and line[21] in "A ":
                out.write(line)
            elif line.startswith("HETATM") and "HOH" not in line[17:20]:
                try:
                    x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                    lig_atoms.append((x, y, z))
                except ValueError:
                    pass
    return cleaned, _first_ligand_cluster(lig_atoms)


def extract_cocrystal_ligand(pdb_path: Path) -> Path | None:
    """Extract the non-water, non-protein HETATM records into their own PDB file."""
    hetatm = [l for l in open(pdb_path, errors="ignore") if l.startswith("HETATM") and "HOH" not in l[17:20]]
    if not hetatm:
        return None
    lig = DATA_DIR / f"{pdb_path.stem}_ligand.pdb"
    with open(lig, "w") as out:
        out.writelines(hetatm)
        out.write("END\n")
    return lig


def binding_box(protein_atoms, lig_atoms, padding: float = 8.0, min_size: float = 20.0):
    """Grid box centered on co-crystallized ligand when available, else whole protein."""
    if lig_atoms:
        center = tuple(sum(a[i] for a in lig_atoms) / len(lig_atoms) for i in range(3))
        size = [min(max((max(a[i] for a in lig_atoms) - min(a[i] for a in lig_atoms)) + 2 * padding, min_size), 30.0) for i in range(3)]
        return center, size
    xs = [a[0] for a in protein_atoms]
    ys = [a[1] for a in protein_atoms]
    zs = [a[2] for a in protein_atoms]
    center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2)
    size = [max(max(a) - min(a) + 2 * padding, min_size) for a in (xs, ys, zs)]
    return center, size


def prepare_ligand(smiles: str, out_dir: Path) -> Path:
    """RDKit 3D conformer -> Meeko -> PDBQT for Vina."""
    from meeko import MoleculePreparation

    mol = make_3d_mol(smiles)
    prep = MoleculePreparation()
    setups = prep.prepare(mol)
    if not setups:
        raise RuntimeError(f"Meeko could not prepare: {smiles}")
    pdbqt = out_dir / "ligand.pdbqt"
    with open(pdbqt, "w") as f:
        f.write(prep.write_pdbqt_string())
    return pdbqt


def run_vina(receptor_pdb: Path, ligand_pdbqt: Path, center, size, out_dir: Path, exhaustiveness: int = 8) -> float:
    """Deterministic physics docking via the Vina binary. Returns best affinity (kcal/mol)."""
    vina = ensure_vina()
    out_pdbqt = out_dir / "out.pdbqt"
    log_path = out_dir / "vina.log"
    cmd = [
        vina,
        "--receptor", str(receptor_pdb),
        "--ligand", str(ligand_pdbqt),
        "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
        "--size_x", f"{size[0]:.1f}", "--size_y", f"{size[1]:.1f}", "--size_z", f"{size[2]:.1f}",
        "--out", str(out_pdbqt),
        "--exhaustiveness", str(exhaustiveness),
        "--cpu", "4",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    log_path.write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Vina failed:\n{result.stdout}\n{result.stderr}")
    match = re.search(r"^\s*1\s+([-\d.]+)", result.stdout, re.MULTILINE)
    if not match:
        raise RuntimeError(f"Cannot parse Vina affinity from:\n{result.stdout}")
    return float(match.group(1))


def dock(smiles: str, pdb_id: str, workdir: str = None, exhaustiveness: int = 8) -> dict:
    """End-to-end deterministic docking for one molecule. Returns scores + artifact paths."""
    workdir = Path(workdir) if workdir else OUTPUT_DIR / pdb_id
    workdir.mkdir(parents=True, exist_ok=True)
    pdb_path = fetch_pdb(pdb_id)
    receptor, lig_atoms = clean_receptor(pdb_path)
    protein_atoms = _read_atom_coords(receptor)
    center, size = binding_box(protein_atoms, lig_atoms)
    ligand = prepare_ligand(smiles, workdir)
    affinity = run_vina(receptor, ligand, center, size, workdir, exhaustiveness=exhaustiveness)
    cocrystal = extract_cocrystal_ligand(pdb_path)
    return {
        "smiles": smiles,
        "pdb_id": pdb_id,
        "affinity_kcal_mol": affinity,
        "binding_box_center": center,
        "binding_box_size": size,
        "receptor_pdb": str(receptor),
        "pose_pdbqt": str(workdir / "out.pdbqt"),
        "cocrystal_pdb": str(cocrystal) if cocrystal else None,
    }


def _read_atom_coords(pdb_path: Path) -> list[tuple[float, float, float]]:
    coords = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM"):
                try:
                    coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                except ValueError:
                    pass
    return coords


if __name__ == "__main__":
    import sys

    s = sys.argv[1] if len(sys.argv) > 1 else "CC(=O)OC1=CC=CC=C1C(=O)O"
    pdb = sys.argv[2] if len(sys.argv) > 2 else "4RVI"
    print(dock(s, pdb))
