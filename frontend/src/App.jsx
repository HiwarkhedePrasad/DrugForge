import React, { useEffect, useRef, useState } from "react";
import { startRun, getRun } from "./api.js";

function toViewUrl(absPath) {
  if (!absPath || absPath.startsWith("error")) return null;
  const idx = absPath.indexOf("outputs");
  if (idx === -1) return null;
  return "/static/" + absPath.slice(idx).replace(/\\/g, "/");
}

const STAGE_COLORS = {
  generate: "#8ab4ff",
  validate: "#fdd663",
  admet: "#ff8ab4",
  dock: "#7ee0a3",
  critic: "#c79bff",
};

function RunForm({ onSubmit, disabled }) {
  const [request, setRequest] = useState(
    "Find an inhibitor of BACE1 for Alzheimer's that crosses the blood-brain barrier"
  );
  const [pdb, setPdb] = useState("4RVI");
  const [bbb, setBbb] = useState(true);

  return (
    <form
      className="panel run-form"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit({ request, pdb_id: pdb.trim(), require_bbb: bbb });
      }}
    >
      <h2>New campaign</h2>
      <label>
        Objective
        <textarea
          rows={3}
          value={request}
          onChange={(e) => setRequest(e.target.value)}
        />
      </label>
      <div className="row">
        <label>
          Target (PDB ID)
          <input value={pdb} onChange={(e) => setPdb(e.target.value)} />
        </label>
        <label className="check">
          <input type="checkbox" checked={bbb} onChange={(e) => setBbb(e.target.checked)} />
          Require BBB permeability
        </label>
      </div>
      <button type="submit" disabled={disabled} className="primary">
        {disabled ? "Running…" : "Start drug loop"}
      </button>
    </form>
  );
}

function LogLine({ evt, i }) {
  const round = `R${evt.round ?? "?"}`;
  const c = STAGE_COLORS[evt.type] ?? "#9aa5c4";
  if (evt.type === "generate") {
    return (
      <div className="log-line">
        <span className="round" style={{ color: c }}>{round}</span>
        <span>LLM generated {evt.candidates?.length ?? 0} candidates</span>
      </div>
    );
  }
  if (evt.type === "validate") {
    return (
      <div className="log-line">
        <span className="round" style={{ color: c }}>{round}</span>
        <span>
          RDKit: <b>{evt.passed?.length ?? 0} passed</b> drug-likeness
          {evt.dropped?.length ? `, ${evt.dropped.length} dropped` : ""}
        </span>
      </div>
    );
  }
  if (evt.type === "admet") {
    return (
      <div className="log-line">
        <span className="round" style={{ color: c }}>{round}</span>
        <span>
          ADMET: <b>{evt.passed?.length ?? 0} passed</b> safety gates
          {evt.dropped?.length ? `, ${evt.dropped.length} dropped` : ""}
        </span>
      </div>
    );
  }
  if (evt.type === "dock") {
    return (
      <div className="log-line">
        <span className="round" style={{ color: c }}>{round}</span>
        <span>
          Vina docked <code title={evt.smiles}>{evt.smiles.slice(0, 42)}…</code> →{" "}
          <b>{evt.affinity_kcal_mol?.toFixed(2)}</b> kcal/mol
          {evt.pocket?.length ? ` | pocket: ${evt.pocket.join(", ")}` : ""}
          {evt.hbonds ? ` | H-bonds: ${evt.hbonds}` : ""}
        </span>
      </div>
    );
  }
  if (evt.type === "dock_error") {
    return (
      <div className="log-line">
        <span className="round" style={{ color: "#ff6b6b" }}>{round}</span>
        <span className="err">Docking failed: {evt.error}</span>
      </div>
    );
  }
  if (evt.type === "critic") {
    const dec = evt.verdict?.decision;
    return (
      <div className="log-line">
        <span className="round" style={{ color: c }}>{round}</span>
        <span>
          Critic: <b>{dec === "accept" ? "ACCEPT" : "mutate"}</b>
          {dec === "mutate" ? " - proposing modifications, looping back" : ""}
        </span>
      </div>
    );
  }
  return (
    <div className="log-line">
      <span className="round" style={{ color: c }}>{round}</span>
      <span>{JSON.stringify(evt).slice(0, 160)}</span>
    </div>
  );
}

function AdmetChip({ label, value }) {
  const bad = value !== undefined && value > 0.5;
  return (
    <span className={`chip ${bad ? "bad" : "good"}`} title={`${label} = ${value ?? "n/a"}`}>
      {label}: {value !== undefined ? value.toFixed(2) : "n/a"}
    </span>
  );
}

function CandidateCard({ item, rank, active, onSelect, onView }) {
  const admet = item.admet ?? {};
  return (
    <div
      className={`candidate ${active ? "active" : ""}`}
      onClick={() => onSelect(item)}
    >
      <div className="cand-head">
        <span className="rank">#{rank + 1}</span>
        <code>{item.smiles}</code>
      </div>
      <div className="cand-metrics">
        <span className="metric" title="binding energy">
          <b>{item.affinity_kcal_mol?.toFixed(2)}</b> kcal/mol
        </span>
        <span className="metric" title="drug-likeness">
          QED <b>{item.QED?.toFixed(2)}</b>
        </span>
        <span className="metric" title="lipophilicity">
          logP <b>{item.logP?.toFixed(1)}</b>
        </span>
      </div>
      <div className="chips">
        <AdmetChip label="BBB" value={admet.BBB_Martins} />
        <AdmetChip label="hERG" value={admet.hERG} />
        <AdmetChip label="DILI" value={admet.DILI} />
        <AdmetChip label="AMES" value={admet.AMES} />
      </div>
      {item.interactions?.pocket_residues?.length > 0 && (
        <div className="pocket-line">
          pocket:{" "}
          {item.interactions.pocket_residues
            .slice(0, 6)
            .map((r) => `${r.resname}${r.resnum} (${r.min_distance}Å)`)
            .join(", ")}
          {item.interactions.hbond_count ? ` · H-bonds: ${item.interactions.hbond_count}` : ""}
        </div>
      )}
      {active && item.views && (
        <div className="view-tabs">
          {[
            ["2d", "2D"],
            ["3d", "3D conformer"],
            ["complex", "Docking complex"],
            ["pocket", "Binding pocket"],
          ].map(([k, label]) => (
            <button key={k} onClick={(e) => { e.stopPropagation(); onView(k); }}>
              {label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Viewer({ candidate, tab }) {
  if (!candidate || !candidate.views) {
    return <div className="panel viewer empty">Select a candidate to inspect.</div>;
  }
  const views = candidate.views;
  if (tab === "2d") {
    const url = toViewUrl(views["2d"]);
    return url ? (
      <div className="panel viewer">
        <img src={url} alt="2D structure" />
      </div>
    ) : (
      <div className="panel viewer empty">2D render unavailable ({views["2d"]})</div>
    );
  }
  const url = toViewUrl(views[tab]);
  if (!url) return <div className="panel viewer empty">View unavailable.</div>;
  return <iframe className="panel viewer" src={url} title={tab} />;
}

function App() {
  const [runId, setRunId] = useState(null);
  const [status, setStatus] = useState("idle");
  const [events, setEvents] = useState([]);
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);
  const [tab, setTab] = useState("complex");
  const logRef = useRef(null);

  const running = status === "running";

  useEffect(() => {
    if (!runId) return;
    let stopped = false;
    const tick = async () => {
      try {
        const r = await getRun(runId);
        if (stopped) return;
        setStatus(r.status);
        setEvents(r.events ?? []);
        if (r.report) setReport(r.report);
        if (r.error) setError(r.error);
      } catch (e) {
        if (!stopped) setError(String(e));
      }
    };
    tick();
    const iv = setInterval(tick, 2000);
    return () => {
      stopped = true;
      clearInterval(iv);
    };
  }, [runId]);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [events.length]);

  useEffect(() => {
    if (report?.ranked?.length && !selected) setSelected(report.ranked[0]);
  }, [report]);

  const handleSubmit = async (spec) => {
    setError(null);
    setReport(null);
    setEvents([]);
    setSelected(null);
    setStatus("starting");
    try {
      const { run_id } = await startRun(spec);
      setRunId(run_id);
      setStatus("running");
    } catch (e) {
      setError(String(e));
      setStatus("idle");
    }
  };

  const verdict = report?.verdict;

  return (
    <div className="app">
      <header>
        <div className="logo">⌬</div>
        <div>
          <h1>Deterministic Drug Loop</h1>
          <p>LLM proposes → RDKit validates → ADMET gates → Vina docks → LLM criticizes</p>
        </div>
        <span className={`status ${running ? "running" : status}`}>
          {running ? "● running" : status === "done" ? "● done" : status === "error" ? "● error" : "○ idle"}
        </span>
      </header>

      <main>
        <aside>
          <RunForm onSubmit={handleSubmit} disabled={running} />
          <div className="panel log-panel">
            <h2>Pipeline log</h2>
            <div className="log" ref={logRef}>
              {events.length === 0 && <div className="log-empty">No events yet. Start a run.</div>}
              {events.map((evt, i) => (
                <LogLine key={i} evt={evt} i={i} />
              ))}
              {running && <div className="log-empty blink">waiting on deterministic engines…</div>}
            </div>
          </div>
          {error && <div className="error-box">{error}</div>}
        </aside>

        <section className="results">
          {report ? (
            <>
              <div className={`verdict ${report.accepted ? "accept" : "reject"}`}>
                {report.accepted ? "CANDIDATE ACCEPTED" : "NO ACCEPTABLE CANDIDATE"} (round {report.round})
                {report.accepted && (
                  <span className="verdict-best"> best: {report.best_smiles}</span>
                )}
              </div>
              {verdict && verdict.issues?.length > 0 && (
                <div className="panel critic-notes">
                  <h2>Critic's notes</h2>
                  <ul>{verdict.issues.map((s, i) => <li key={i}>{s}</li>)}</ul>
                  {verdict.mutation_instructions?.length > 0 && (
                    <>
                      <h3>Mutation instructions (next round)</h3>
                      <ul>{verdict.mutation_instructions.map((s, i) => <li key={i}>{s}</li>)}</ul>
                    </>
                  )}
                </div>
              )}
              <h2 className="section-title">Ranked candidates</h2>
              <div className="candidate-list">
                {report.ranked.map((item, i) => (
                  <CandidateCard
                    key={item.smiles + i}
                    item={item}
                    rank={i}
                    active={selected?.smiles === item.smiles}
                    onSelect={(c) => setSelected(c)}
                    onView={setTab}
                  />
                ))}
              </div>
              <h2 className="section-title">Inspection</h2>
              <Viewer candidate={selected} tab={tab} />
            </>
          ) : (
            <div className="panel empty-state">
              {running || status === "starting"
                ? "Pipeline is executing. Deterministic engines are working, results appear here."
                : "Configure a campaign and start the loop."}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
