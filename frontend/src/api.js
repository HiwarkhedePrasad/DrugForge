export async function startRun({ request, pdb_id, require_bbb }) {
  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ request, pdb_id, require_bbb }),
  });
  if (!res.ok) throw new Error(`backend error ${res.status}`);
  return res.json();
}

export async function getRun(runId) {
  const res = await fetch(`/api/run/${runId}`);
  if (!res.ok) throw new Error(`backend error ${res.status}`);
  return res.json();
}
