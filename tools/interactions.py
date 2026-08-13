import math
import re
from pathlib import Path

PDB_ATOM_RE = re.compile(
    r"^(ATOM|HETATM)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S)?\s*(\d+)\s+"
    r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)"
)


def parse_pdb_atoms(text: str) -> list[dict]:
    """Parse ATOM/HETATM records (PDB or PDBQT — same column layout)."""
    atoms = []
    for line in text.splitlines():
        m = PDB_ATOM_RE.match(line)
        if not m:
            continue
        rec, serial, name, resname, chain, resnum, x, y, z = m.groups()
        elem = re.sub(r"\d+", "", name.strip())[:1].upper() if name.strip() else "C"
        atoms.append(
            {
                "record": rec,
                "serial": int(serial),
                "name": name.strip(),
                "elem": elem,
                "resname": resname.strip(),
                "chain": chain,
                "resnum": int(resnum),
                "coords": (float(x), float(y), float(z)),
            }
        )
    return atoms


def _dist(a, b) -> float:
    dx, dy, dz = (a[i] - b[i] for i in range(3))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def pdbqt_to_pdb(pdbqt_text: str) -> str:
    """Convert the first (best) Vina pose from PDBQT to strict PDB, preserving coordinates."""
    blocks = re.split(r"MODEL\s+\d+", pdbqt_text)
    if len(blocks) > 1:
        pdbqt_text = blocks[1]
    pdbqt_text = pdbqt_text.split("ENDMDL")[0]
    lines_out = []
    for line in pdbqt_text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        lines_out.append(line[:54].rstrip())
    return "\n".join(lines_out) + "\nEND\n"


def analyze_pose(receptor_pdb: str | Path, pose_pdbqt_text: str, pocket_cutoff: float = 5.0, hbond_cutoff: float = 3.4) -> dict:
    """Deterministic interaction analysis of a docked pose against the receptor.

    Returns pocket residues (any atom within cutoff of the ligand), per-residue
    minimum contact distance, and H-bond candidates (N/O donor-acceptor pairs).
    """
    receptor_atoms = parse_pdb_atoms(Path(receptor_pdb).read_text(errors="ignore"))
    ligand_atoms = parse_pdb_atoms(pose_pdbqt_text)
    if not ligand_atoms:
        return {"error": "no ligand atoms found in pose"}

    residues = {}
    for r in receptor_atoms:
        key = (r["chain"], r["resnum"])
        residues.setdefault(key, {"resname": r["resname"], "atoms": []})
        residues[key]["atoms"].append(r)

    contact_residues = []
    hbonds = []
    for (chain, resnum), res in residues.items():
        min_dist = float("inf")
        closest = None
        for ra in res["atoms"]:
            for la in ligand_atoms:
                d = _dist(ra["coords"], la["coords"])
                if d < min_dist:
                    min_dist = d
                    closest = (ra["name"], la["name"])
        if min_dist < pocket_cutoff:
            contact_residues.append(
                {
                    "chain": chain,
                    "resnum": resnum,
                    "resname": res["resname"],
                    "min_distance": round(min_dist, 2),
                    "contact_atom": closest[0],
                    "ligand_atom": closest[1],
                }
            )
        if not closest:
            continue
        for ra in res["atoms"]:
            if ra["elem"] not in ("N", "O"):
                continue
            for la in ligand_atoms:
                if la["elem"] not in ("N", "O"):
                    continue
                d = _dist(ra["coords"], la["coords"])
                if d < hbond_cutoff:
                    hbonds.append(
                        {
                            "receptor": f"{res['resname']}{resnum}-{ra['name']}",
                            "ligand": la["name"],
                            "distance": round(d, 2),
                        }
                    )

    contact_residues.sort(key=lambda r: r["min_distance"])
    hbonds.sort(key=lambda h: h["distance"])
    hbonds = hbonds[:12]
    return {
        "pocket_residues": contact_residues,
        "residue_count": len(contact_residues),
        "hbond_candidates": hbonds,
        "hbond_count": len(hbonds),
        "ligand_atom_count": len(ligand_atoms),
    }


def pocket_residue_lists(receptor_pdb: str | Path, pose_pdbqt_text: str, cutoff: float = 5.0) -> tuple[list[int], dict]:
    """Residue numbers within `cutoff` of the ligand (for 3Dmol styling) + contact details."""
    info = analyze_pose(receptor_pdb, pose_pdbqt_text, pocket_cutoff=cutoff)
    if "pocket_residues" not in info:
        return [], info
    resnums = [r["resnum"] for r in info["pocket_residues"]]
    return resnums, info