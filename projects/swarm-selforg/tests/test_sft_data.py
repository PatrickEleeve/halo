"""Unit tests for v2 round-3 SFT data generation (quotas, format round-trip, filters, seed disjointness, determinism)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.data.llm_offline import canonical_completion
from swarm_selforg.data.sft import (
    COMMON_VERB_CAPS,
    DEFAULT_EVAL_SEED_START,
    DEFAULT_HOLDOUT_EVAL_SEED_START,
    DEFAULT_TRAIN_SEED_START,
    RARE_VERB_FLOORS,
    SFTConfig,
    filter_sample,
    generate_sft_datasets,
    make_sft_row,
    select_balanced_rows,
    validate_seed_partitions,
)
from swarm_selforg.text.grammar import parse_action
from swarm_selforg.text.prompts import OBS_PREFIX, SYSTEM_PROMPT


def test_verb_quotas_caps_and_floors_on_fixture():
    # Build a synthetic pool with excess common verbs and sufficient rare verbs across all 3 sources.
    pool = []
    sources = ("teacher_decentral", "best_of_k", "teacher_central")
    fams = ("pipeline", "layered_random", "scarce_cap")
    verbs_to_counts = {
        "claim": 300,
        "work": 300,
        "wait": 250,
        "offer": 250,
        "grant": 60,
        "revoke": 60,
        "release": 60,
        "sign_txn": 60,
        "drop_txn": 60,
        "propose_handoff": 60,
        "accept": 60,
        "reclaim": 60,
        "complete": 60,
        "disconnect": 40,
        "send": 40,
    }
    idx = 0
    for verb, count in verbs_to_counts.items():
        for i in range(count):
            idx += 1
            src = sources[i % 3]
            fam = fams[i % 3]
            obs = f"[tick {i}/60] you=A00 id={idx}\nAction:"
            act = f"Action: {verb} T{i:03d}" if verb in ("claim", "work", "complete", "release", "reclaim") else f"Action: {verb}"
            pool.append(
                make_sft_row(
                    obs_text=obs,
                    action_text=act,
                    source=src,
                    n_agents=8,
                    family=fam,
                    seed=i,
                    tick=i,
                    agent_id="A00",
                    decision_type="contested",
                    verb=verb,
                )
            )

    target_n = 200
    selected = select_balanced_rows(pool, target_n, seed=0)
    assert len(selected) == target_n
    vc = Counter(r["verb"] for r in selected)
    for verb, cap in COMMON_VERB_CAPS.items():
        assert vc[verb] / target_n <= cap + 1e-9, f"{verb} exceeded cap: {vc[verb]}/{target_n}"
    for verb, (lo, _hi) in RARE_VERB_FLOORS.items():
        assert vc[verb] / target_n >= lo - 1e-9, f"{verb} below floor: {vc[verb]}/{target_n}"


def test_filters_drop_idle_wait_zero_demand_grant_cycle_and_non_local_central():
    scen = generate(TaskGenConfig(family="scarce_cap", n_agents=8, task_per_agent=2.0), seed=0)
    env = SwarmEnv(EnvConfig(max_ticks=60, fanout_cap=2))
    obs = env.reset_scenario(scen)

    # Idle agent A00 with visible matching free task doing wait -> dropped
    _, _, drop = filter_sample(
        world=env.world,
        agent_id="A00",
        obs_text=obs["A00"],
        action_text="Action: wait",
        step_status="ok",
        source="teacher_decentral",
        recent_grant_ops={},
    )
    assert drop == "idle_wait"

    # Short-window grant<->revoke cycle -> dropped
    peer_no_s0 = next(a for a in sorted(env.world.agents) if a != "A00" and not env.world.has_cap(a, "s0"))
    _, _, drop_cyc = filter_sample(
        world=env.world,
        agent_id="A00",
        obs_text=obs["A00"],
        action_text=f"Action: grant {peer_no_s0} s0 0",
        step_status="ok",
        source="teacher_decentral",
        recent_grant_ops={("A00", peer_no_s0, "s0"): ("revoke", 0)},
        cycle_window=3,
    )
    assert drop_cyc == "grant_revoke_cycle"

    # Central teacher action referencing a legal task not present in agent's local obs -> dropped
    open_tid = next(
        t.id
        for t in env.world.tasks.values()
        if t.state.value == "open" and t.holder is None and t.skill in env.world.effective_caps("A00")
    )
    _, _, drop_nonlocal = filter_sample(
        world=env.world,
        agent_id="A00",
        obs_text="[tick 0/60] you=A00 caps=s0\n[board: ready, visible] none\nAction:",
        action_text=f"Action: claim {open_tid}",
        step_status="ok",
        source="teacher_central",
        recent_grant_ops={},
    )
    assert drop_nonlocal == "central_non_local"


def test_small_generation_format_roundtrip_disjointness_and_determinism(tmp_path):
    cfg = SFTConfig(
        n_train=60,
        n_eval=15,
        horizon=30,
        n_agents=(8,),
        families=("layered_random", "scarce_cap"),
        seed=7,
    )
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    res1 = generate_sft_datasets(cfg, out_dir=out1, stats_path=out1 / "stats.md")
    generate_sft_datasets(cfg, out_dir=out2, stats_path=out2 / "stats.md")

    # Byte-identical reproducibility
    assert (out1 / "sft_train.jsonl").read_bytes() == (out2 / "sft_train.jsonl").read_bytes()
    assert (out1 / "sft_eval.jsonl").read_bytes() == (out2 / "sft_eval.jsonl").read_bytes()

    train_rows = [json.loads(line) for line in (out1 / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_rows = [json.loads(line) for line in (out1 / "sft_eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(train_rows) > 0 and len(eval_rows) > 0

    # Format round-trip & schema check
    required_meta = {"source", "N", "family", "seed", "tick", "agent_id", "decision_type", "verb"}
    for row in train_rows + eval_rows:
        assert required_meta <= set(row.keys())
        msgs = row["prompt"]
        assert len(msgs) == 3
        assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"].startswith(OBS_PREFIX)
        assert not msgs[1]["content"].endswith("Action:")
        asst = msgs[2]["content"]
        assert msgs[2]["role"] == "assistant"
        assert asst.startswith("Action: ") and "\n" not in asst
        assert canonical_completion(asst) == asst
        parsed = parse_action(asst, agent=row["agent_id"], inc=0)
        assert parsed.kind == row["verb"]

    # Strict train / eval / 100-state holdout seed disjointness
    train_keys = {(r["family"], r["N"], r["seed"]) for r in train_rows}
    eval_keys = {(r["family"], r["N"], r["seed"]) for r in eval_rows}
    assert train_keys.isdisjoint(eval_keys)
    assert res1["train_seeds"].isdisjoint(res1["eval_seeds"])
    assert all(DEFAULT_TRAIN_SEED_START <= s < DEFAULT_EVAL_SEED_START for s in res1["train_seeds"])
    assert all(DEFAULT_EVAL_SEED_START <= s < DEFAULT_HOLDOUT_EVAL_SEED_START for s in res1["eval_seeds"])

    # Partition validator catches overlap
    with pytest.raises(ValueError):
        validate_seed_partitions(0, 100, 100)
    with pytest.raises(ValueError):
        validate_seed_partitions(0, 100, 200, train_used={100})
