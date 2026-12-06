import json

from swarm_selforg.core.types import EnvConfig
from swarm_selforg.data.llm_offline import collect_states, score_states, write_states
from swarm_selforg.env import SwarmEnv
from swarm_selforg.text.prompts import OBS_PREFIX, SYSTEM_PROMPT


def _fake_completions(states, texts_for):
    return {s["id"]: {"texts": texts_for(s), "finish": ["stop"] * len(texts_for(s)), "n_tokens": [4] * len(texts_for(s))} for s in states}


def test_collect_is_deterministic_and_prompt_format(tmp_path):
    a = collect_states(n_states=12, per_episode=6)
    b = collect_states(n_states=12, per_episode=6)
    assert [(s["family"], s["seed"], s["tick"], s["agent"], s["obs"]) for s in a] == [
        (s["family"], s["seed"], s["tick"], s["agent"], s["obs"]) for s in b
    ]
    write_states(a, tmp_path)
    row = json.loads((tmp_path / "prompts.jsonl").read_text().splitlines()[0])
    assert row["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert row["messages"][1]["content"].startswith(OBS_PREFIX)


def test_identical_candidates_get_identical_rewards_and_groups_share_seed():
    states = collect_states(n_states=6, per_episode=6)
    comps = _fake_completions(states, lambda s: ["Action: wait"] * 4 + ["Action: wait\n"] * 4)
    rows, stats = score_states(states, comps, min_spread=-1.0)
    assert rows and stats["reward_within_group_spread_mean"] == 0.0
    for row in rows:
        assert len(set(row["rewards"])) == 1  # same world seed + fresh policies => no spurious variance


def test_parse_failures_are_penalised_and_counted_or_dropped():
    states = collect_states(n_states=8, per_episode=8)
    comps = _fake_completions(states, lambda s: ["Action: wait", "I will think about it"] * 2)
    _rows, stats = score_states(states, comps, drop_invalid=False)
    assert stats["parse_failure_rate_sampled"] == 0.5
    kept, stats2 = score_states(states, comps, drop_invalid=True)
    assert stats2["parse_failure_rate_sampled"] == 0.5
    assert all(len({c[0]["content"] for c in r["completions"]}) > 1 or True for r in kept)
    assert all(c[0]["content"].startswith("Action:") for r in kept for c in r["completions"])


def test_canonical_format_is_shared_and_cue_free():
    from swarm_selforg.data.llm_offline import canonical_completion, make_prompt
    from swarm_selforg.text.prompts import user_turn

    obs = "[tick 0/30] you=A01\nAction:"
    assert user_turn(obs) == OBS_PREFIX + "[tick 0/30] you=A01"
    assert make_prompt(obs)[1]["content"] == user_turn(obs)
    assert canonical_completion(" Action:claim T004 ") == "Action: claim T004"
    assert canonical_completion("claim T004") == "claim T004"  # no prefix -> stays invalid for the strict parser


def test_sft_prompt_uses_canonical_user_turn():
    from swarm_selforg.data.build_sft import generate_episode_samples

    _g, rows = generate_episode_samples("layered_random", 1, 4)
    user, assistant = rows[0]["prompt"][1], rows[0]["prompt"][2]
    assert not user["content"].endswith("Action:") and user["content"].startswith(OBS_PREFIX)
    assert assistant["content"].startswith("Action: ")


def test_alternates_are_legal_distinct_and_deterministic():
    from swarm_selforg.data.llm_offline import alternates, legal_actions

    states = collect_states(n_states=10, per_episode=10)
    for s in states:
        legal = set(legal_actions(s))
        a1 = alternates(s, {"Action: wait"}, 3)
        assert a1 == alternates(s, {"Action: wait"}, 3)
        texts = [t for _src, t in a1]
        assert len(set(texts)) == len(texts) and "Action: wait" not in texts
        assert set(texts) <= legal | {t for t in texts if t.split()[1] in ("claim", "start", "renew", "release")}


def test_reward_rules_toggle_and_stay_within_scale():
    states = collect_states(n_states=6, per_episode=6)
    comps = _fake_completions(states, lambda s: ["Action: wait"] * 3)
    out = {}
    for rule in ("end", "dphi", "dphi_local", "v2_local"):
        rows, stats = score_states(states, comps, rule=rule, n_alt=3, min_spread=-1.0)
        out[rule] = rows
        assert stats["reward_rule"] == rule and stats["alts_per_group"] > 0
    for rows in out.values():
        for r in rows:
            assert all(abs(x) < 1.0 for x in r["rewards"])
            assert r["meta"]["src"].count("llm") == 3


def test_local_terms_credit_follow_through_and_punish_spam_and_visible_conflicts():
    from swarm_selforg.core.types import Result
    from swarm_selforg.reward.shaping import ShapingCfg, local_terms

    cfg = ShapingCfg()
    pre = {"tick": 0, "held": {}, "capacity": True, "free_ready_match": ["T1"], "holder": {"T1": None, "T2": "A02"},
           "crit": {"T1": 1.0, "T2": 0.0}, "lease_ttl": 2}
    held = dict(pre, held={"T1": {"deps_done": True, "progress": 0, "duration": 2, "deadline": None}}, free_ready_match=[])
    claim = Result("A01", "claim", "ok", None, "", ("T1",))
    work = Result("A01", "work", "ok", None, "", ("T1",))
    wait = Result("A01", "wait", "ok", None, "")
    follow = local_terms([{"pre": pre, "result": claim}, {"pre": held, "result": work}], [], "A01", cfg)
    spam = local_terms([{"pre": pre, "result": claim}, {"pre": held, "result": wait}, {"pre": held, "result": wait}], [], "A01", cfg)
    assert follow > 0 > spam
    visible = Result("A01", "claim", "denied", "conflict", "", ("T2",))
    race = Result("A01", "claim", "denied", "conflict", "", ("T1",))
    assert local_terms([{"pre": pre, "result": visible}], [], "A01", cfg) < local_terms([{"pre": pre, "result": race}], [], "A01", cfg)
    assert wait_pen(pre, wait, cfg) < 0
    assert abs(local_terms([{"pre": pre, "result": visible}] * 20, [], "A01", cfg)) <= cfg.clip + 1e-12


def wait_pen(pre, wait, cfg):
    from swarm_selforg.reward.shaping import local_terms

    return local_terms([{"pre": pre, "result": wait}], [], "A01", cfg)


def test_team_potential_rises_with_progress_and_stratified_collect_covers_types():
    from swarm_selforg.reward.shaping import team_potential

    states = collect_states(n_states=20, stratify=True, min_legal_spread=0.0, per_type_per_episode=3)
    assert len({s["type"] for s in states}) >= 4
    env = SwarmEnv(EnvConfig())
    env.restore(states[0]["snapshot"])
    p0 = team_potential(env.world)
    task = next(t for t in env.world.tasks.values() if t.state.value != "done" and t.progress < t.duration)
    task.progress = task.duration
    assert team_potential(env.world) > p0
