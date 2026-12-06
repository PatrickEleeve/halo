import math

from swarm_selforg.data.build_env_dataset import build_rows
from swarm_selforg.data.build_offline_grpo import build_offline_rows
from swarm_selforg.data.build_sft import build_sft_dataset
from swarm_selforg.eval.suite import run_suite
from swarm_selforg.text.grammar import parse_action


def test_env_dataset_rows():
    rows = build_rows(families=["pipeline"], episodes_per_family=4, n_agents=8)
    assert len(rows) == 4
    assert {"prompt", "family", "seed", "gen_cfg_json", "focal_agent", "teammate_seed"} <= set(rows[0])
    assert sorted({r["focal_agent"] for r in rows}) == ["A00", "A01", "A02", "A03"]


def test_sft_rows_parse_and_wait_cap():
    rows = build_sft_dataset(families=["pipeline"], seeds=[0], n_agents=4)
    assert rows
    assert all(row["prompt"][-1]["role"] == "assistant" for row in rows)
    assert all(row["prompt"][-1]["content"].startswith("Action:") for row in rows)
    assert all("assistant" not in row for row in rows)
    assert all(parse_action(row["prompt"][-1]["content"]).kind for row in rows)
    waits = sum(row["prompt"][-1]["content"].endswith("wait") for row in rows)
    assert waits / len(rows) <= 0.31


def test_offline_rows_schema_and_nontrivial_rewards():
    rows = build_offline_rows(seeds=[0], n_agents=4, k=6)
    assert rows
    for row in rows:
        assert len(row["completions"]) == len(row["rewards"])
        assert len(row["completions"]) >= 4
        assert all(math.isfinite(x) for x in row["rewards"])
        assert max(row["rewards"]) - min(row["rewards"]) > 1e-6
        assert row["prompt"][0]["role"] == "system"
        assert row["completions"][0][0]["role"] == "assistant"


def test_eval_suite_writes_rows(tmp_path):
    rows = run_suite(["backoff"], [0], ["pipeline"], 4, tmp_path)
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.csv").exists()
    assert any(row.get("metric") == "G" for row in rows)
