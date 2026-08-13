import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from agent import llm, visualize
from tools import admet_tools, docking_tools, interactions as interactions_tools, rdkit_tools
from tools.docking_tools import OUTPUT_DIR

MAX_ROUNDS = 3
N_CANDIDATES = 3


class DrugState(TypedDict, total=False):
    request: str
    pdb_id: str
    require_bbb: bool
    round: int
    candidates: list[dict]
    validated: list[dict]
    admet_ok: list[dict]
    docked: list[dict]
    report: dict
    accepted: bool
    log_cb: object


def _emit(state: DrugState, event: dict):
    cb = state.get("log_cb")
    if cb:
        cb(event)


def node_generate(state: DrugState) -> dict:
    context = ""
    if state.get("validated"):
        context = "Previous validated candidates: " + json.dumps(
            [v["smiles"] for v in state["validated"]]
        )
    cands = llm.generate_candidates(state["request"], context, n=N_CANDIDATES)
    _emit(state, {"type": "generate", "round": state.get("round", 0) + 1, "candidates": cands})
    return {"candidates": cands, "round": state.get("round", 0) + 1}


def node_validate(state: DrugState) -> dict:
    measured = []
    dropped = []
    for c in state.get("candidates", []):
        s = c.get("smiles", "").strip()
        props = rdkit_tools.validate_and_measure(s)
        if rdkit_tools.drug_likeness_ok(props):
            measured.append({**c, **props})
        else:
            dropped.append({"smiles": s, "reason": props.get("error") or ", ".join(props.get("lipinski_violations", []))})
    _emit(state, {"type": "validate", "round": state.get("round", 1), "passed": measured, "dropped": dropped})
    return {"validated": measured, "valid_dropped": dropped}


def node_admet(state: DrugState) -> dict:
    ok = []
    dropped = []
    for v in state.get("validated", []):
        preds = admet_tools.predict(v["smiles"])
        passed, failures = admet_tools.passes_filters(preds, require_bbb=state.get("require_bbb", False))
        entry = {**v, "admet": {k: round(val, 3) for k, val in preds.items()}}
        if passed:
            ok.append(entry)
        else:
            dropped.append({"smiles": v["smiles"], "failed_gates": failures})
    _emit(state, {"type": "admet", "round": state.get("round", 1), "passed": ok, "dropped": dropped})
    return {"admet_ok": ok, "admet_dropped": dropped}


def node_dock(state: DrugState) -> dict:
    results = []
    round_no = state.get("round", 1)
    for i, c in enumerate(state.get("admet_ok", [])):
        try:
            workdir = OUTPUT_DIR / state["pdb_id"] / f"round_{round_no}" / str(i)
            docked = docking_tools.dock(c["smiles"], state["pdb_id"], workdir=str(workdir))
            entry = {**c, **docked}
            entry["views"] = visualize.render_candidate(
                c["smiles"], docked, OUTPUT_DIR / state["pdb_id"] / f"round_{round_no}", i
            )
            pose_text = Path(docked["pose_pdbqt"]).read_text(errors="ignore")
            entry["interactions"] = interactions_tools.analyze_pose(docked["receptor_pdb"], pose_text)
            results.append(entry)
            pocket = [f"{r['resname']}{r['resnum']}" for r in entry["interactions"].get("pocket_residues", [])[:8]]
            _emit(state, {
                "type": "dock",
                "round": round_no,
                "smiles": c["smiles"],
                "affinity_kcal_mol": docked["affinity_kcal_mol"],
                "pocket": pocket,
                "hbonds": entry["interactions"].get("hbond_count", 0),
                "views": entry["views"],
            })
        except Exception as e:
            _emit(state, {"type": "dock_error", "round": round_no, "smiles": c["smiles"], "error": str(e)})
    return {"docked": results}


def node_criticize(state: DrugState) -> dict:
    if not state.get("docked"):
        return {"accepted": False, "report": {"error": "no candidates survived the pipeline"}, "mutate_next": True}
    ranked = sorted(state["docked"], key=lambda r: r.get("affinity_kcal_mol", 0.0))
    verdict = llm.criticize(ranked, state["request"], state.get("round", 1))
    accepted = verdict.get("decision") == "accept"
    report = {
        "round": state.get("round", 1),
        "accepted": accepted,
        "best_smiles": verdict.get("best_smiles") or ranked[0]["smiles"],
        "best_affinity": ranked[0].get("affinity_kcal_mol"),
        "verdict": verdict,
        "ranked": [{k: v for k, v in r.items() if k not in ("admet",)} | {"admet": r.get("admet", {})} for r in ranked],
    }
    _emit(state, {"type": "critic", "round": state.get("round", 1), "verdict": verdict, "report": report})
    return {"accepted": accepted, "report": report}


def route_after_critic(state: DrugState) -> str:
    if state.get("accepted"):
        return "end"
    if (state.get("round") or 0) >= MAX_ROUNDS:
        return "end"
    return "retry"


def build_graph():
    g = StateGraph(DrugState)
    g.add_node("generate", node_generate)
    g.add_node("validate", node_validate)
    g.add_node("admet", node_admet)
    g.add_node("dock", node_dock)
    g.add_node("criticize", node_criticize)

    g.set_entry_point("generate")
    g.add_edge("generate", "validate")
    g.add_edge("validate", "admet")
    g.add_edge("admet", "dock")
    g.add_edge("dock", "criticize")
    g.add_conditional_edges(
        "criticize",
        route_after_critic,
        {"retry": "generate", "end": END},
    )
    return g.compile()


def run(request: str, pdb_id: str, require_bbb: bool = False, verbose: bool = True, log_cb=None) -> dict:
    graph = build_graph()
    final = graph.invoke(
        {
            "request": request,
            "pdb_id": pdb_id,
            "require_bbb": require_bbb,
            "round": 0,
            "log_cb": log_cb,
        }
    )
    if verbose:
        r = final.get("report", {})
        print("\n===== FINAL REPORT =====")
        print(f"Accepted: {r.get('accepted', 'N/A')}")
        print(f"Best molecule: {r.get('best_smiles')}")
        print(f"Best binding: {r.get('best_affinity')}")
        if r.get("ranked"):
            print("Ranked candidates:")
            for item in r["ranked"]:
                print(
                    f"  {item.get('smiles'):45s} dG={item.get('affinity_kcal_mol', 0):7.2f} "
                    f"QED={item.get('QED', 0):.2f} logP={item.get('logP', 0):.1f}"
                )
            best = r["ranked"][0]
            views = best.get("views", {})
            if views:
                print("\nVisualizations:")
                for kind, path in views.items():
                    print(f"  [{kind}] {path}")
                import webbrowser

                target = views.get("complex") or views.get("3d") or views.get("2d")
                if isinstance(target, str) and not target.startswith("error"):
                    print(f"\nOpening in browser: {target}")
                    webbrowser.open("file:///" + str(target).replace("\\", "/"))
    return final


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("request", nargs="?", default="Find an inhibitor of BACE1 for Alzheimer's that crosses the blood-brain barrier")
    p.add_argument("--pdb", default="4RVI")
    p.add_argument("--no-bbb", action="store_true", help="do not require BBB permeability")
    args = p.parse_args()
    run(args.request, args.pdb, require_bbb=not args.no_bbb)
