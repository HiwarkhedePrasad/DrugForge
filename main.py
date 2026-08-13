from agent.graph import run

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Deterministic Drug Loop - LLM orchestrates, hard code tests")
    p.add_argument("request", nargs="?", default="Find an inhibitor of BACE1 for Alzheimer's that crosses the blood-brain barrier")
    p.add_argument("--pdb", default="4RVI", help="RCSB PDB ID of the target protein")
    p.add_argument("--no-bbb", action="store_true", help="do not enforce BBB permeability gate")
    args = p.parse_args()
    run(args.request, args.pdb, require_bbb=not args.no_bbb)
