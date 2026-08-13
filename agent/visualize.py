import hashlib
import io
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw

from tools import interactions
from tools.rdkit_tools import make_3d_mol

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _hash_smiles(smiles: str) -> str:
    return hashlib.sha1(smiles.encode()).hexdigest()[:8]


def render_2d(smiles: str, out_path: Path) -> Path:
    """Deterministic 2D structure diagram via RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Draw.MolToFile(mol, str(out_path), size=(600, 400), fitImage=True)
    return out_path


def _mol_to_pdb_block(mol: Chem.Mol) -> str:
    pdb = io.StringIO()
    w = Chem.PDBWriter(pdb)
    w.write(mol)
    w.close()
    return pdb.getvalue()


def _view3d(width: int = 1000, height: int = 700):
    import py3Dmol

    return py3Dmol.view(width=width, height=height)


def _finalize_html(html: str, title: str, out_path: Path) -> Path:
    html = html.replace("<body>", "<body style='margin:0;background:#0f1220'>", 1)
    html = html.replace("<title></title>", f"<title>{title}</title>", 1)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def render_3d_molecule(smiles: str, out_path: Path) -> Path:
    """Rotatable 3D pre-docking conformer (RDKit ETKDG), WebGL."""
    mol = make_3d_mol(smiles)
    view = _view3d()
    view.addModel(_mol_to_pdb_block(mol), "pdb")
    view.setStyle({"stick": {"colorscheme": "Jmol"}, "sphere": {"scale": 0.25}})
    view.setBackgroundColor("#0f1220")
    view.zoomTo()
    return _finalize_html(view._make_html(), f"3D conformer - {smiles}", out_path)


def _pose_text(receptor_pdb: str, pose_pdbqt: str) -> tuple[str, str]:
    """Best Vina pose converted to strict PDB (exact docked coordinates)."""
    raw = Path(pose_pdbqt).read_text(errors="ignore")
    pdb = interactions.pdbqt_to_pdb(raw)
    return pdb, raw


def render_docking_complex(receptor_pdb: str, pose_pdbqt: str, cocrystal_pdb: str | None, out_path: Path) -> Path:
    """Full complex: protein + exact Vina pose (camera centered on the ligand)."""
    receptor = Path(receptor_pdb).read_text(errors="ignore")
    pose_pdb, _ = _pose_text(receptor_pdb, pose_pdbqt)
    cocrystal = Path(cocrystal_pdb).read_text(errors="ignore") if cocrystal_pdb else ""

    view = _view3d()
    view.addModel(receptor, "pdb")
    view.setStyle({"model": 0}, {"cartoon": {"color": "spectrum", "opacity": 0.55}})
    model_idx = 1
    if cocrystal:
        view.addModel(cocrystal, "pdb")
        view.setStyle({"model": model_idx}, {"wireframe": {"color": "#666c8a", "radius": 0.15}})
        model_idx += 1
    view.addModel(pose_pdb, "pdb")
    view.setStyle(
        {"model": model_idx},
        {"stick": {"colorscheme": "Jmol", "radius": 0.22}, "sphere": {"scale": 0.28}},
    )
    view.setBackgroundColor("#0f1220")
    view.zoomTo({"model": model_idx}, 300)
    return _finalize_html(view._make_html(), "Docking complex (Vina pose)", out_path)


def render_binding_pocket(receptor_pdb: str, pose_pdbqt: str, out_path: Path, cutoff: float = 5.0) -> Path:
    """Binding pocket: receptor residues within `cutoff` A of the docked pose as sticks,
    H-bond candidates as lines, camera zoomed to the ligand."""
    receptor = Path(receptor_pdb).read_text(errors="ignore")
    pose_pdb, raw_pose = _pose_text(receptor_pdb, pose_pdbqt)
    resnums, info = interactions.pocket_residue_lists(receptor_pdb, raw_pose, cutoff=cutoff)
    if info.get("error"):
        raise RuntimeError(info["error"])

    view = _view3d()
    view.addModel(receptor, "pdb")
    view.setStyle(
        {"model": 0, "resi": resnums},
        {"stick": {"colorscheme": "elem", "radius": 0.16}},
    )
    view.setStyle(
        {"model": 0, "not": {"resi": resnums}},
        {"cartoon": {"color": "spectrum", "opacity": 0.12}},
    )
    pose_idx = 1
    view.addModel(pose_pdb, "pdb")
    view.setStyle(
        {"model": pose_idx},
        {"stick": {"colorscheme": "Jmol", "radius": 0.24}, "sphere": {"scale": 0.3}},
    )
    view.setBackgroundColor("#0f1220")
    view.zoomTo({"model": pose_idx}, 300)

    # H-bond candidate lines (receptor N/O <-> ligand N/O)
    lines = []
    lig_atoms = interactions.parse_pdb_atoms(pose_pdb)
    rec_atoms = interactions.parse_pdb_atoms(receptor)
    for hb in info.get("hbond_candidates", []):
        target_name = hb["receptor"].split("-")[1]
        target_res = hb["receptor"].split("-")[0]
        resnum = int(re.sub(r"\D", "", target_res) or 0)
        rec = next((a for a in rec_atoms if a["resnum"] == resnum and a["name"] == target_name), None)
        lig = next((a for a in lig_atoms if a["name"] == hb["ligand"]), None)
        if rec and lig:
            lines.append((rec["coords"], lig["coords"]))
    for (s, e) in lines:
        view.addLine({"start": {"x": s[0], "y": s[1], "z": s[2]},
                      "end": {"x": e[0], "y": e[1], "z": e[2]},
                      "color": "yellow", "dashed": True, "radius": 0.08})

    html = view._make_html()
    pocket_note = ", ".join(
        f"{r['resname']}{r['resnum']}({r['min_distance']}A)" for r in info["pocket_residues"][:12]
    )
    html = html.replace(
        "</body>",
        f"<div style='position:fixed;bottom:8px;left:14px;font:11px Consolas,monospace;color:#8a93c0;background:#12172bcc;padding:6px 10px;border-radius:6px;border:1px solid #232b4a'>"
        f"pocket: {pocket_note} | H-bonds: {info['hbond_count']}</div></body>",
        1,
    )
    return _finalize_html(html, "Binding pocket (Vina pose)", out_path)


def render_candidate(smiles: str, dock_result: dict, out_dir: Path, idx: int) -> dict:
    """Render 2D + 3D conformer + full complex + binding pocket for one candidate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{idx:02d}_{_hash_smiles(smiles)}"
    paths = {}
    jobs = {
        "2d": lambda: render_2d(smiles, out_dir / f"{tag}_2d.png"),
        "3d": lambda: render_3d_molecule(smiles, out_dir / f"{tag}_3d.html"),
    }
    if dock_result and dock_result.get("pose_pdbqt"):
        jobs["complex"] = lambda: render_docking_complex(
            dock_result["receptor_pdb"], dock_result["pose_pdbqt"],
            dock_result.get("cocrystal_pdb"), out_dir / f"{tag}_docking.html",
        )
        jobs["pocket"] = lambda: render_binding_pocket(
            dock_result["receptor_pdb"], dock_result["pose_pdbqt"],
            out_dir / f"{tag}_pocket.html",
        )
    for kind, job in jobs.items():
        try:
            paths[kind] = str(job())
        except Exception as e:
            paths[kind] = f"error: {e}"
    return paths
