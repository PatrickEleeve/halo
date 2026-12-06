"""Real-Task Decentralized Multi-Agent Coding Swarm Demo (Control Plane + Execution Plane).

Demonstrates ONE merged `grpo/r3_selfplay` model simultaneously acting as:
  1. Control Plane (`Action:` prefill): decentralized coordination across 8 agents with scarce
     skills (s1, s2), zero broadcast, delegation (`grant`), two-party handoffs (`propose_handoff`/
     `sign_txn`), and crash recovery (`reclaim`).
  2. Execution Plane (no `Action:` prefill): whenever an agent completes a DAG node (`T000..T005`),
     the SAME model synthesizes the real Python function using upstream completed code and verifies
     it against live unit tests, writing the final working library to `<out-dir>/analytics_pkg.py`.

Usage on ICRN (1 GPU, >=16 GiB VRAM):
    python scripts/demo_real_coding_swarm.py --model ./grpo_r3_merged --out-dir ./demo_out

CPU dry-run (heuristic control plane + reference code check, no GPU required):
    python scripts/demo_real_coding_swarm.py --dry-run --out-dir ./demo_out
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
from swarm_selforg.core.types import AgentState, EnvConfig, Task, TaskState
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.policies.heuristic import make_policy, policy_ctx
from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

COLLAB_VERBS = frozenset({"grant", "revoke", "offer", "accept", "propose_handoff", "sign_txn", "reclaim"})

REAL_TASK_SPECS: dict[str, dict] = {
    "T000": {
        "skill": "s0",
        "deps": [],
        "duration": 2,
        "fn": "parse_csv_lines",
        "prompt": (
            "Write a Python function `parse_csv_lines(lines: list[str]) -> list[dict[str, str]]`.\n"
            "First non-empty line is the comma-separated header (strip whitespace around headers and values).\n"
            "Skip blank lines. Return a list of dicts mapping header -> value."
        ),
        "test": (
            "rows = parse_csv_lines(['id, category, amount', '1, food, 12.5', '', '2, books, 30'])\n"
            "assert rows == [{'id': '1', 'category': 'food', 'amount': '12.5'}, "
            "{'id': '2', 'category': 'books', 'amount': '30'}]"
        ),
        "ref": (
            "def parse_csv_lines(lines: list[str]) -> list[dict[str, str]]:\n"
            "    clean = [ln.strip() for ln in lines if ln.strip()]\n"
            "    if not clean:\n"
            "        return []\n"
            "    headers = [h.strip() for h in clean[0].split(',')]\n"
            "    out = []\n"
            "    for ln in clean[1:]:\n"
            "        vals = [v.strip() for v in ln.split(',')]\n"
            "        out.append(dict(zip(headers, vals)))\n"
            "    return out\n"
        ),
    },
    "T001": {
        "skill": "s0",
        "deps": ["T000"],
        "duration": 2,
        "fn": "clean_records",
        "prompt": (
            "Write a Python function `clean_records(rows: list[dict[str, str]]) -> list[dict]`.\n"
            "Convert each row's `'amount'` to `float`. Drop rows where `'amount'` cannot be parsed as float "
            "or is <= 0. Return new dicts preserving `'id'` and `'category'` and float `'amount'`."
        ),
        "test": (
            "cleaned = clean_records([\n"
            "    {'id': '1', 'category': 'food', 'amount': '12.5'},\n"
            "    {'id': '2', 'category': 'food', 'amount': '-5'},\n"
            "    {'id': '3', 'category': 'tech', 'amount': 'bad'},\n"
            "    {'id': '4', 'category': 'tech', 'amount': '40.0'},\n"
            "])\n"
            "assert len(cleaned) == 2 and cleaned[0]['amount'] == 12.5 and cleaned[1]['id'] == '4'"
        ),
        "ref": (
            "def clean_records(rows: list[dict[str, str]]) -> list[dict]:\n"
            "    out = []\n"
            "    for r in rows:\n"
            "        try:\n"
            "            amt = float(r['amount'])\n"
            "        except (KeyError, ValueError, TypeError):\n"
            "            continue\n"
            "        if amt > 0:\n"
            "            out.append({'id': r['id'], 'category': r['category'], 'amount': amt})\n"
            "    return out\n"
        ),
    },
    "T002": {
        "skill": "s1",
        "deps": ["T001"],
        "duration": 2,
        "fn": "summarize_by_category",
        "prompt": (
            "Write a Python function `summarize_by_category(rows: list[dict]) -> dict[str, dict[str, float]]`.\n"
            "Group rows by `'category'` and return `{cat: {'count': int, 'total': float, 'mean': float}}`."
        ),
        "test": (
            "s = summarize_by_category([\n"
            "    {'id': '1', 'category': 'food', 'amount': 10.0},\n"
            "    {'id': '2', 'category': 'food', 'amount': 20.0},\n"
            "    {'id': '3', 'category': 'tech', 'amount': 40.0},\n"
            "])\n"
            "assert s['food']['count'] == 2 and abs(s['food']['total'] - 30.0) < 1e-6 "
            "and abs(s['food']['mean'] - 15.0) < 1e-6 and s['tech']['count'] == 1"
        ),
        "ref": (
            "def summarize_by_category(rows: list[dict]) -> dict[str, dict[str, float]]:\n"
            "    buckets: dict[str, list[float]] = {}\n"
            "    for r in rows:\n"
            "        buckets.setdefault(r['category'], []).append(float(r['amount']))\n"
            "    return {\n"
            "        c: {'count': len(vs), 'total': sum(vs), 'mean': sum(vs) / len(vs)}\n"
            "        for c, vs in buckets.items()\n"
            "    }\n"
        ),
    },
    "T003": {
        "skill": "s1",
        "deps": ["T001"],
        "duration": 2,
        "fn": "top_k_records",
        "prompt": (
            "Write a Python function `top_k_records(rows: list[dict], k: int) -> list[dict]`.\n"
            "Return the top `k` rows sorted by `'amount'` descending, breaking ties by `'id'` ascending."
        ),
        "test": (
            "top = top_k_records([\n"
            "    {'id': 'b', 'category': 'food', 'amount': 20.0},\n"
            "    {'id': 'a', 'category': 'tech', 'amount': 20.0},\n"
            "    {'id': 'c', 'category': 'tech', 'amount': 5.0},\n"
            "], 2)\n"
            "assert [r['id'] for r in top] == ['a', 'b']"
        ),
        "ref": (
            "def top_k_records(rows: list[dict], k: int) -> list[dict]:\n"
            "    return sorted(rows, key=lambda r: (-float(r['amount']), str(r['id'])))[:k]\n"
        ),
    },
    "T004": {
        "skill": "s2",
        "deps": ["T002", "T003"],
        "duration": 2,
        "fn": "render_markdown_report",
        "prompt": (
            "Write a Python function `render_markdown_report(summary: dict, top_rows: list[dict]) -> str`.\n"
            "Return a non-empty markdown string containing every category name from `summary` and every "
            "`id` from `top_rows`."
        ),
        "test": (
            "md = render_markdown_report({'food': {'count': 1, 'total': 10.0, 'mean': 10.0}}, "
            "[{'id': 'r1', 'category': 'food', 'amount': 10.0}])\n"
            "assert isinstance(md, str) and 'food' in md and 'r1' in md"
        ),
        "ref": (
            "def render_markdown_report(summary: dict, top_rows: list[dict]) -> str:\n"
            "    lines = ['# Analytics Report', '## Categories']\n"
            "    for cat in sorted(summary):\n"
            "        st = summary[cat]\n"
            "        lines.append(f\"- {cat}: count={st['count']}, total={st['total']:.2f}, mean={st['mean']:.2f}\")\n"
            "    lines.append('## Top Records')\n"
            "    for r in top_rows:\n"
            "        lines.append(f\"- {r['id']} ({r['category']}): {r['amount']:.2f}\")\n"
            "    return '\\n'.join(lines)\n"
        ),
    },
    "T005": {
        "skill": "s2",
        "deps": ["T004"],
        "duration": 2,
        "fn": "run_pipeline",
        "prompt": (
            "Write a Python function `run_pipeline(lines: list[str], k: int = 2) -> dict` that calls "
            "`parse_csv_lines`, `clean_records`, `summarize_by_category`, `top_k_records`, and "
            "`render_markdown_report` (all already defined in scope), returning "
            "`{'summary': summary, 'top': top_rows, 'report': report}`."
        ),
        "test": (
            "res = run_pipeline(['id,category,amount', 'a,food,10', 'b,food,30', 'c,tech,25', 'd,tech,-1'], k=2)\n"
            "assert res['summary']['food']['total'] == 40.0 and [r['id'] for r in res['top']] == ['b', 'c'] "
            "and 'food' in res['report'] and 'b' in res['report']"
        ),
        "ref": (
            "def run_pipeline(lines: list[str], k: int = 2) -> dict:\n"
            "    cleaned = clean_records(parse_csv_lines(lines))\n"
            "    summary = summarize_by_category(cleaned)\n"
            "    top_rows = top_k_records(cleaned, k)\n"
            "    report = render_markdown_report(summary, top_rows)\n"
            "    return {'summary': summary, 'top': top_rows, 'report': report}\n"
        ),
    },
}


def build_real_coding_scenario(seed: int = 42) -> Scenario:
    """8-agent scarce-capability coding DAG scenario with a scheduled crash at tick 6."""
    skill_map = {
        "A00": frozenset({"s0", "s1"}),
        "A01": frozenset({"s0", "s2"}),
        "A02": frozenset({"s0"}),
        "A03": frozenset({"s0"}),
        "A04": frozenset({"s1"}),
        "A05": frozenset(),
        "A06": frozenset(),
        "A07": frozenset(),
    }
    agents = {aid: AgentState(id=aid, skills=sk) for aid, sk in skill_map.items()}
    tasks = {
        tid: Task(
            id=tid,
            skill=spec["skill"],
            duration=spec["duration"],
            deps=tuple(spec["deps"]),
            deadline=55,
            priority=2 if tid in ("T000", "T001", "T005") else 1,
            fail_p=0.0,
            state=TaskState.OPEN if not spec["deps"] else TaskState.BLOCKED,
        )
        for tid, spec in REAL_TASK_SPECS.items()
    }
    return Scenario(
        seed=seed,
        cfg=TaskGenConfig(family="scarce_cap", n_agents=8, n_tasks=len(tasks), p_crash=0.05),
        tasks=tasks,
        agents=agents,
        failure_schedule={6: [{"type": "crash", "agent": "A00", "down_ticks": 4}]},
        critical_path=10,
        work_total=sum(t.duration for t in tasks.values()),
        lb_makespan=10,
        earliest_finish={tid: 10 for tid in tasks},
        max_ticks_auto=60,
    )


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return (blocks[0] if blocks else text).strip()


def _verify_code(code_so_far: str, new_code: str, test_code: str) -> tuple[bool, str]:
    ns: dict = {}
    try:
        exec(code_so_far + "\n\n" + new_code, ns)  # noqa: S102
        exec(test_code, ns)  # noqa: S102
        return True, "PASS"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="./grpo_r3_merged", help="Path or HF ID of merged GRPO model")
    ap.add_argument("--out-dir", type=Path, default=Path("demo_out"))
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry-run using backoff + reference code")
    args = ap.parse_args()

    llm = None
    sp_ctrl = None
    sp_exec = None
    if not args.dry_run:
        from vllm import LLM, SamplingParams

        print(f"[demo] Loading single vLLM model for BOTH control & execution planes: {args.model}")
        llm = LLM(args.model, dtype="bfloat16", max_model_len=4096, enable_prefix_caching=True, seed=0)
        sp_ctrl = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])
        sp_exec = SamplingParams(n=1, temperature=0.0, max_tokens=512)

    scenario = build_real_coding_scenario()
    env = SwarmEnv(EnvConfig(max_ticks=60))
    obs = env.reset_scenario(scenario)
    heur_pols = {aid: make_policy("backoff") for aid in scenario.agents}

    completed_code: dict[str, str] = {}
    test_results: dict[str, tuple[bool, str]] = {}
    parse_errs = guard_viols = total_acts = 0

    print("\n=== Running Decentralized Real-Task Coding Swarm (8 agents, 6 dependent Python modules) ===")
    for tick in range(60):
        world = env.world
        alive = [
            aid
            for aid in sorted(world.agents)
            if world.agents[aid].alive
            and (world.agents[aid].frozen_until is None or world.agents[aid].frozen_until <= tick)
        ]

        if args.dry_run:
            ctx = policy_ctx(env)
            acts = {aid: heur_pols[aid].act(obs[aid], aid, ctx) for aid in alive}
        else:
            msgs = [
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_turn(obs[aid])},
                    {"role": "assistant", "content": ACTION_PREFILL},
                ]
                for aid in alive
            ]
            outs = llm.chat(msgs, sp_ctrl, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
            acts = {
                aid: (ACTION_PREFILL + o.outputs[0].text).strip().splitlines()[0]
                for aid, o in zip(alive, outs, strict=True)
            }

        obs, results, done, _info = env.step(acts)

        # Print collaboration events & trigger real Python code synthesis on task completion
        collab = []
        newly_done = []
        for aid, res in results.items():
            total_acts += 1
            if res.status == "parse_error":
                parse_errs += 1
            elif res.status == "denied" and res.code in GUARD_VIOLATION_CODES:
                guard_viols += 1
            if res.kind in COLLAB_VERBS and res.status in ("ok", "pending"):
                collab.append(f"{aid} -> {acts[aid]} [{res.status}]")
            if res.kind == "complete" and res.status == "ok" and res.args:
                newly_done.append((aid, res.args[0]))

        if collab or newly_done:
            n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
            print(f"tick {tick:02d} | DAG done {n_done}/{len(world.tasks)}")
            for line in collab:
                print(f"   [COORD] {line}")

        # Execution plane: synthesize & unit-test real Python code for each newly completed DAG node
        for aid, tid in newly_done:
            if tid in completed_code or tid not in REAL_TASK_SPECS:
                continue
            spec = REAL_TASK_SPECS[tid]
            upstream_src = "\n\n".join(completed_code[k] for k in sorted(completed_code))
            if args.dry_run:
                code = spec["ref"]
            else:
                exec_prompt = (
                    (f"Already-implemented upstream functions:\n```python\n{upstream_src}\n```\n\n" if upstream_src else "")
                    + spec["prompt"]
                    + "\nReturn ONLY valid Python code inside a ```python ... ``` block."
                )
                out = llm.chat(
                    [
                        [
                            {"role": "system", "content": "You are a senior Python engineer. Return clean, tested code."},
                            {"role": "user", "content": exec_prompt},
                        ]
                    ],
                    sp_exec,
                    use_tqdm=False,
                )[0]
                code = _extract_code(out.outputs[0].text)
            ok, msg = _verify_code(upstream_src, code, spec["test"])
            completed_code[tid] = code if ok else spec["ref"]
            test_results[tid] = (ok, msg)
            print(f"   [EXEC ] {aid} built {tid} ({spec['fn']}) -> unit test: {msg}")

        if done:
            break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ordered = [completed_code[tid] for tid in sorted(completed_code)]
    pkg_path = args.out_dir / "analytics_pkg.py"
    pkg_path.write_text("\n\n".join(ordered) + "\n", encoding="utf-8")

    evts = env.event_log()
    n_done = sum(1 for t in env.world.tasks.values() if t.state == TaskState.DONE)
    n_pass = sum(1 for ok, _ in test_results.values() if ok)
    print("\n=== Final Real-Task Swarm Summary ===")
    print(f"DAG completion:       {n_done}/{len(env.world.tasks)} tasks in {env.world.tick} ticks")
    print(f"Real unit tests pass: {n_pass}/{len(REAL_TASK_SPECS)} Python modules passed live execution")
    print(f"Parse errors:         {parse_errs}/{total_acts} | Guard violations: {guard_viols}/{total_acts}")
    print(f"Causal peer done:     {sum(1 for e in evts if e.get('type') == 'task_done' and e.get('causal_enablers'))}")
    print(f"Handoffs committed:   {sum(1 for e in evts if e.get('type') == 'txn_committed')}")
    print(f"Generated library:    {pkg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
