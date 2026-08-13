from functools import lru_cache

from rdkit import Chem

_ADMET_THRESHOLDS = {
    "BBB_Martins": 0.5,
    "hERG": 0.5,
    "ClinTox": 0.5,
    "AMES": 0.5,
    "DILI": 0.5,
    "CYP1A2_Veith": 0.5,
    "CYP2C9_Veith": 0.5,
    "CYP2C19_Veith": 0.5,
    "CYP2D6_Veith": 0.5,
    "CYP3A4_Veith": 0.5,
}

ENDPOINT_LABELS = {
    "BBB_Martins": "BBB permeability (1 = crosses)",
    "hERG": "hERG blockade risk (1 = blocker)",
    "ClinTox": "clinical toxicity (1 = toxic)",
    "AMES": "AMES mutagenicity (1 = mutagenic)",
    "DILI": "drug-induced liver injury (1 = risk)",
    "CYP1A2_Veith": "CYP1A2 inhibition (1 = inhibitor)",
    "CYP2C9_Veith": "CYP2C9 inhibition (1 = inhibitor)",
    "CYP2C19_Veith": "CYP2C19 inhibition (1 = inhibitor)",
    "CYP2D6_Veith": "CYP2D6 inhibition (1 = inhibitor)",
    "CYP3A4_Veith": "CYP3A4 inhibition (1 = inhibitor)",
}


@lru_cache(maxsize=1)
def _model():
    from admet_ai import ADMETModel

    return ADMETModel()


def predict(smiles: str) -> dict:
    """Run the full ADMET-AI endpoint panel. Higher = more of the listed property."""
    if Chem.MolFromSmiles(smiles) is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    preds = _model().predict(smiles)
    out = {}
    for ep in _ADMET_THRESHOLDS:
        if ep in preds:
            out[ep] = float(preds[ep])
    return out


def passes_filters(preds: dict, require_bbb: bool = False) -> tuple[bool, list[str]]:
    """Deterministic safety gates. Returns (ok, list of failed gates)."""
    failures = []
    if require_bbb and preds.get("BBB_Martins", 1.0) < _ADMET_THRESHOLDS["BBB_Martins"]:
        failures.append(f"BBB_Martins={preds.get('BBB_Martins', float('nan')):.2f} < 0.5")
    if preds.get("hERG", 0.0) > _ADMET_THRESHOLDS["hERG"]:
        failures.append(f"hERG={preds.get('hERG', float('nan')):.2f} > 0.5")
    if preds.get("ClinTox", 0.0) > _ADMET_THRESHOLDS["ClinTox"]:
        failures.append(f"ClinTox={preds.get('ClinTox', float('nan')):.2f} > 0.5")
    if preds.get("AMES", 0.0) > _ADMET_THRESHOLDS["AMES"]:
        failures.append(f"AMES={preds.get('AMES', float('nan')):.2f} > 0.5")
    if preds.get("DILI", 0.0) > _ADMET_THRESHOLDS["DILI"]:
        failures.append(f"DILI={preds.get('DILI', float('nan')):.2f} > 0.5")
    return len(failures) == 0, failures


def profile(smiles: str) -> dict:
    """Full profile with endpoint labels, for the LLM critic."""
    preds = predict(smiles)
    labeled = {ENDPOINT_LABELS.get(k, k): round(v, 3) for k, v in preds.items()}
    ok, failures = passes_filters(preds)
    return {"predictions": labeled, "passed_safety_gates": ok, "failed_gates": failures}


if __name__ == "__main__":
    import json
    import sys

    for s in sys.argv[1:] or ["CC(=O)OC1=CC=CC=C1C(=O)O"]:
        print(s)
        print(json.dumps(profile(s), indent=2))
