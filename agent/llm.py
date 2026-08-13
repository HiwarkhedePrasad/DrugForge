import json
import os
import re
import warnings

from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://openrouter.ai/api/v1"
GENERATE_SYSTEM = """You are a computational medicinal chemist proposing candidate molecules.
Respond with STRICT JSON only, no markdown fences:
{"molecules": [{"smiles": "...", "rationale": "one short sentence"}]}
Constraints: valid SMILES, obey Lipinski's Rule of 5, keep molecules small and drug-like."""

CRITIC_SYSTEM = """You are a rigorous medicinal chemistry reviewer evaluating deterministic docking, pose-interaction and ADMET results.
- Docking affinity (kcal/mol, more negative = stronger binding): acceptable if <= -6.5
- Prefer molecules that passed all ADMET safety gates
- GROUNDING RULE: the "interactions" field is deterministic pose analysis (pocket residues within 5A, H-bond candidates within 3.4A computed from the actual Vina pose). You must base ALL statements about binding-site contacts, hydrogen bonds, salt bridges or pocket complementarity ONLY on those measured contacts. Never claim an interaction with a residue that is not listed in the pose analysis.
Respond with STRICT JSON only, no markdown fences:
{"decision": "accept" or "mutate", "best_smiles": "<SMILES>", "issues": ["..."], "mutation_instructions": ["concrete chemical modifications"]}
If the best candidate passed safety gates and affinity is acceptable, decide "accept". Otherwise "mutate" with specific, chemically plausible instructions."""


def _key() -> str:
    return os.getenv("OPENROUTER_API_KEY", "").strip()


def _client():
    from openai import OpenAI

    return OpenAI(base_url=BASE_URL, api_key=_key())


def has_real_llm() -> bool:
    k = _key()
    return bool(k) and "your-key" not in k


def _json_completion(system: str, user: str, temperature: float = 0.4) -> dict:
    from openai import OpenAI

    client = _client()
    resp = client.chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    text = resp.choices[0].message.content
    return json.loads(text)


def generate_candidates(request: str, context: str = "", n: int = 3) -> list[dict]:
    """LLM proposes n candidate molecules as SMILES strings."""
    user = f"User request: {request}\nCurrent round context:\n{context}\nGenerate {n} candidate molecules."
    if has_real_llm():
        try:
            data = _json_completion(GENERATE_SYSTEM, user)
            return data.get("molecules", [])
        except Exception as e:
            warnings.warn(f"LLM generation failed, falling back to mock: {e}")
    return _mock_generate(n)


def criticize(results: list[dict], request: str, round_no: int) -> dict:
    """LLM critic reads hard numbers, decides accept vs mutate and proposes fixes."""
    summary = json.dumps(results, indent=1)
    user = (
        f"Request: {request}\nRound {round_no} deterministic results:\n{summary}\n"
        "Decide accept or mutate, with best_smiles and actionable mutation instructions."
    )
    if has_real_llm():
        try:
            return _json_completion(CRITIC_SYSTEM, user, temperature=0.2)
        except Exception as e:
            warnings.warn(f"LLM critic failed, falling back to mock: {e}")
    return _mock_critic(results)


def _mock_generate(n: int) -> list[dict]:
    seeds = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",
        "O=C(NCC1CCNCC1)C1=CC=C(F)C=C1",
        "CCOc1ccc2nc(N)nc(N)c2c1",
        "CC1=CC=C(C(=O)NC2=CC=CC=C2)C=C1",
        "OC1=CC=C(CN2CCC(C3=CC=CC=C3)CC2)C=C1",
    ]
    return [{"smiles": s, "rationale": "mock proposal"} for s in seeds[:n]]


def _mock_critic(results: list[dict]) -> dict:
    best = min(results, key=lambda r: r.get("affinity_kcal_mol", 0.0)) if results else {}
    return {
        "decision": "mutate",
        "best_smiles": best.get("smiles", ""),
        "issues": ["mock critic: requires real LLM for judgment"],
        "mutation_instructions": ["replace a phenyl ring with pyridine to adjust logP"],
    }
