import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.graph import run as pipeline_run
from tools.docking_tools import OUTPUT_DIR

app = FastAPI(title="Deterministic Drug Loop API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


class RunSpec(BaseModel):
    request: str = "Find an inhibitor of BACE1 for Alzheimer's that crosses the blood-brain barrier"
    pdb_id: str = "4RVI"
    require_bbb: bool = True


_RUNS: dict[str, dict] = {}
_LOCK = threading.Lock()


def _append_event(run_id: str, event: dict):
    with _LOCK:
        run = _RUNS.get(run_id)
        if run is not None:
            run["events"].append(event)


def _execute(run_id: str, spec: RunSpec):
    try:
        report = pipeline_run(
            spec.request,
            spec.pdb_id,
            require_bbb=spec.require_bbb,
            verbose=False,
            log_cb=lambda evt: _append_event(run_id, evt),
        )
        with _LOCK:
            _RUNS[run_id].update({"status": "done", "report": report.get("report", {})})
    except Exception as e:
        with _LOCK:
            _RUNS[run_id].update({"status": "error", "error": str(e)})


@app.post("/api/run")
def start_run(spec: RunSpec):
    run_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _RUNS[run_id] = {"status": "running", "request": spec.request, "pdb_id": spec.pdb_id, "events": [], "report": None}
    threading.Thread(target=_execute, args=(run_id, spec), daemon=True).start()
    return {"run_id": run_id}


@app.get("/api/run/{run_id}")
def get_run(run_id: str):
    with _LOCK:
        run = _RUNS.get(run_id)
    if run is None:
        return {"error": "run not found"}
    return run


@app.get("/api/health")
def health():
    return {"ok": True, "running": sum(1 for r in _RUNS.values() if r["status"] == "running")}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)