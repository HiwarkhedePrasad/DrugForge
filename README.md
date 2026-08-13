# Deterministic Drug Loop

An agentic drug-discovery system where an **LLM only proposes and criticizes** — all chemical testing is executed by deterministic, physics-based and statistical engines (RDKit, ADMET-AI, AutoDock Vina) orchestrated as a LangGraph state machine.

The AI has no authority to evaluate a drug. Its only job is to navigate the search space. Validation is handled by hard code.

## Architecture

```
[ LLM Generator ] ---> proposes SMILES strings
        |
        v
[ RDKit Engine ] -----> deterministic structure validation + Lipinski/Veber/QED/SA
        |               invalid molecules are dropped before anything else runs
        v
[ ADMET Engine ] -----> ADMET-AI pre-trained models: BBB permeability, hERG,
        |               DILI, AMES, ClinTox, CYP450 inhibition
        |               failing candidates are dropped
        v
[ Vina Docking ] -----> AutoDock Vina 1.2.5 (C++ physics engine): docks the 3D
        |               molecule into the target protein (PDB), returns binding
        |               energy (kcal/mol)
        v
[ LLM Critic ] --------> reads the deterministic numbers. If binding is weak or
        |               safety gates failed, proposes concrete mutations and
        |               loops back to the generator (max 3 rounds)
        v
   FINAL REPORT
```

## Install

```powershell
pip install -r requirements.txt
```

The AutoDock Vina binary (`tools/bin/vina.exe`) is downloaded automatically on first docking run. ADMET-AI downloads its pre-trained models on first use.

## Usage

```powershell
# Real LLM (OpenRouter)
# 1. copy .env.example to .env and set your key + model
# 2. run:
python main.py "Find a BACE1 inhibitor for Alzheimer's that crosses the blood-brain barrier" --pdb 4RVI

# No key needed (mock LLM — tests the full deterministic pipeline)
python main.py "Find a BACE1 inhibitor for Alzheimer's" --pdb 4RVI --no-bbb

# Other targets: swap --pdb for any RCSB PDB ID of a druggable protein
```

| Flag | Effect |
|------|--------|
| `--pdb <ID>` | RCSB PDB ID of the target protein (default `4RVI`, BACE1) |
| `--no-bbb` | disable the BBB-permeability safety gate |

## Web UI (React + FastAPI)

Run the whole loop from a browser with live pipeline streaming, ranked candidate cards, ADMET chips, and the 2D / 3D / docking-complex viewers.

```powershell
# terminal 1 — API backend (port 8000)
python run_backend.py

# terminal 2 — React frontend (port 5173)
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The UI streams each stage live (generate → validate → ADMET → dock → critic), shows the critic's verdict and mutation instructions, and lets you inspect any candidate in 2D, 3D, inside the docking complex, or in the binding pocket.

## Visualization

Every docked candidate gets rendered into `outputs/<pdb>/round_<n>/` and the best one auto-opens in your browser:

- **`*_2d.png`** — 2D structure diagram (RDKit)
- **`*_3d.html`** — interactive 3D molecule (WebGL, drag to rotate)
- **`*_docking.html`** — the full target protein (spectrum cartoon) with the AI's docked molecule (Jmol sticks) in the binding site, plus the co-crystallized reference ligand as a wireframe; camera zooms to the docked pose
- **`*_pocket.html`** — the binding pocket: receptor residues within 5 A of the docked pose as sticks with the rest of the protein faded (opacity 0.12), yellow dashed lines for H-bond candidates (< 3.4 A N/O pairs), and an on-screen overlay listing the closest residues with contact distances

Docked poses also get a **deterministic interaction analysis** (`pocket residues`, `H-bond candidates`) computed straight from the Vina pose — the LLM critic is grounded on it and may only cite interactions that actually appear in the analysis.

All views are standalone HTML/PNG files — no Jupyter, no server needed. Requires internet in the browser for the 3Dmol.js CDN.

## Redocking validation

`scripts/redock_validate.py` re-docks the co-crystallized ligand into its own protein and compares the Vina pose against the crystal pose (RMSD) — a sanity check on the docking setup (box placement, receptor prep, ligand typing):

```powershell
# default: 5HU1 (BACE1 + verubecestat)
python scripts/redock_validate.py

# any PDB with a co-crystallized small molecule
python scripts/redock_validate.py --pdb 4RVI
```

Multi-chain PDBs carrying several identical ligand copies are deduplicated (only the first copy is used for the box + comparison), and curated SMILES are used for cases where PDB bond-order inference is unreliable.

## Pipeline stages (all deterministic except the two LLM nodes)

1. **Generate** — LLM proposes N candidate molecules (SMILES) for the target
2. **Validate** — RDKit: chemical validity, MW/LogP/HBD/HBA, rotatable bonds, TPSA, QED, SA score. Any Lipinski/Veber violation kills the molecule.
3. **ADMET** — ADMET-AI neural ensembles score BBB_Martins, hERG, DILI, AMES, ClinTox, 5 CYP450 endpoints. Molecules failing safety gates are dropped. If `--no-bbb` is not set, BBB is mandatory.
4. **Dock** — RDKit generates a 3D conformer (ETKDG + MMFF94), Meeko converts to PDBQT, Vina 1.2.5 docks against the protein (grid centered on the co-crystallized ligand when present) and returns binding energy (kcal/mol, more negative = stronger).
5. **Criticize** — LLM reviews the hard numbers; accepts the best candidate (≥ -6.5 kcal/mol + passing gates) or issues concrete mutation instructions and loops (max 3 rounds).

## Project layout

```
agent/
  llm.py          OpenRouter client (falls back to mock generator/critic without a key)
  graph.py        LangGraph state machine: the agent loop
  visualize.py    2D/3D molecule + docking-complex + binding-pocket renderers (RDKit + py3Dmol)
backend/
  server.py       FastAPI API: run manager, live event streaming, static file serving
frontend/         React + Vite web UI (dark lab theme, live log, candidate viewer)
tools/
  rdkit_tools.py  structure validation + drug-likeness filters
  admet_tools.py  ADMET-AI wrappers + safety gates
  docking_tools.py  PDB fetch, receptor cleaning, binding-box detection, Vina runner
  interactions.py  deterministic pose analysis: pocket residues, H-bond candidates
scripts/
  redock_validate.py  redock co-crystallized ligand -> pose RMSD sanity check
main.py           CLI entry point
```

## Caveats — read before over-trusting results

- Vina docking scores are approximate pose energies, **not** measured binding affinities. They rank candidates, they don't validate drugs.
- ADMET-AI outputs are statistical probabilities; rule-based gates (threshold 0.5) are heuristics.
- This is a **hit-triage system**: it shortlists candidates worth wet-lab testing. Nothing here replaces experimental validation.
- The critic's `-6.5 kcal/mol` acceptance threshold is a tunable constant in `agent/llm.py`.
