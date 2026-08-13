import os
import sys

from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

LIPINSKI = {"MW": 500.0, "LogP": 5.0, "HBD": 5, "HBA": 10}
VEBER = {"NRot": 10, "TPSA": 140.0}


def validate_and_measure(smiles: str) -> dict:
    """Deterministic structure validation + physicochemical descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False, "smiles": smiles, "error": "Impossible chemical structure."}

    canon = Chem.MolToSmiles(mol)
    props = {
        "valid": True,
        "smiles": smiles,
        "canonical": canon,
        "weight": Descriptors.MolWt(mol),
        "logP": Descriptors.MolLogP(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "TPSA": Descriptors.TPSA(mol),
        "nRot": Descriptors.NumRotatableBonds(mol),
        "QED": QED.qed(mol),
        "SA": round(sascorer.calculateScore(mol), 2),
        "formula": Chem.rdMolDescriptors.CalcMolFormula(mol),
    }
    violations = []
    if props["weight"] > LIPINSKI["MW"]:
        violations.append(f"MW {props['weight']:.0f} > {LIPINSKI['MW']}")
    if props["logP"] > LIPINSKI["LogP"]:
        violations.append(f"LogP {props['logP']:.1f} > {LIPINSKI['LogP']}")
    if props["HBD"] > LIPINSKI["HBD"]:
        violations.append(f"HBD {props['HBD']} > {LIPINSKI['HBD']}")
    if props["HBA"] > LIPINSKI["HBA"]:
        violations.append(f"HBA {props['HBA']} > {LIPINSKI['HBA']}")
    if props["nRot"] > VEBER["NRot"]:
        violations.append(f"RotBonds {props['nRot']} > {VEBER['NRot']}")
    if props["TPSA"] > VEBER["TPSA"]:
        violations.append(f"TPSA {props['TPSA']:.0f} > {VEBER['TPSA']}")
    props["lipinski_ok"] = len(violations) == 0
    props["lipinski_violations"] = violations
    return props


def drug_likeness_ok(props: dict) -> bool:
    return props.get("valid", False) and props.get("lipinski_ok", False) and props.get("QED", 0) >= 0.4


def make_3d_mol(smiles: str, seed: int = 42) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv2())
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


if __name__ == "__main__":
    import json

    for s in ["CC(=O)OC1=CC=CC=C1C(=O)O", "this_is_not_chemistry"]:
        print(json.dumps(validate_and_measure(s), indent=2))
