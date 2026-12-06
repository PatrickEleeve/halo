# swarm-selforg

`swarm-selforg` is a pure-Python, zero-dependency multi-agent environment for training and evaluating decentralized self-organization (simplified Python implementation following Loxeon v1.6 semantics). Agents share a task board with no central orchestrator and no broadcast; they coordinate through flat `Action: <verb> <args>` commands:
- Task: `claim`, `work`, `complete`, `release`, `reclaim`, `wait`
- Collab & P2P: `offer`, `accept`, `disconnect`, `send`
- Delegation: `grant`, `revoke`
- Optional co-sign (`enable_txn`): `propose_handoff`, `sign_txn`, `drop_txn`

The core simulator is deterministic, tick-based, replayable, and uses only the Python standard library.

## Install

```bash
pip install .
# development tests
pip install -e '.[dev]'
pytest -q
```

The core package has no third-party runtime dependency:

```bash
python -c "import swarm_selforg.core"
```

## Quickstart

```python
from swarm_selforg import TaskGenConfig, generate
from swarm_selforg.runner.episode import run_episode

scenario = generate(TaskGenConfig(family="layered_random", n_agents=8), seed=123)
result = run_episode(scenario, "backoff")
print(result.score.G, result.score.C, result.score.M, result.end_reason)
```

Other built-in scripted baselines are `idle`, `random`, `greedy`, `backoff`, and `central-greedy`.

## CPU eval smoke

```bash
python -m swarm_selforg.eval.suite --policies backoff central-greedy --seeds 0 1 2 --out results/
```

This writes `results/summary.json` and `results/summary.csv` with global objective `G`, completion `C`, makespan `M`, conflict rate `X`, deadline score `D`, end reasons, and audit metrics.

## Dataset generation

```bash
python -m swarm_selforg.data.build_env_dataset --episodes-per-family 128 --out data/env_grpo_train.jsonl
python -m swarm_selforg.data.build_sft --families pipeline fanout_fanin --out data/sft.jsonl
python -m swarm_selforg.data.build_offline_grpo --seeds 0 1 --out data/offline_grpo.jsonl
```

The default Offline GRPO builder uses heuristic counterfactual candidates. It exposes the row schema and reward path now; endpoint-backed LLM candidate sampling is a later integration step.

## Halo training command

After installing Halo 1.3.0 and this package into the competition image, register the custom environment through the wrapper entrypoint:

```bash
torchrun --nproc_per_node=4 -m swarm_selforg.halo_env.train_env_grpo configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml
```

`configs/halo/offline-grpo-qwen3-4b-instruct-2507.yaml` and `configs/halo/sft-qwen3-4b-instruct-2507.yaml` are corresponding offline/SFT starting configs. They are templates: checkpoint paths, batch sizes, rollout server settings, and the exact model id still need cluster-specific validation.

## Environment properties

- One deterministic sequencer orders simultaneous actions by `sha256(seed, tick, agent)`.
- Rewards are computed only from the JSONL-compatible event log.
- `swarm_selforg.core.log.replay(events)` reconstructs the final world from recorded raw actions.
- Tasks are dependency DAGs with skills, durations, priorities, optional deadlines, per-attempt failure probabilities, and optional crash schedules.
- Leases expire, handoff is a two-party commit with bounded depth, nonces are idempotent, and crashed agents resume with a new incarnation.
- Train families: `pipeline`, `fanout_fanin`, `layered_random`, `diamond_mesh`, `scarce_cap`.
- Held-out families: `long_chain`, `bursty`, `skill_scarce`.

## Source statement

The coordination semantics of this environment (single sequencer, tick clock, task deadlines and terminal states, capability-gated claims, expiring leases, depth-limited handoff with two-party commit, crash/incarnation with stale-session rejection, idempotent nonces) are re-implemented from the public description of the author's Loxeon kernel profile v1.6 (frozen 2026-12-01). No Loxeon source code is included. This environment is not formally verified.

## Current limits

This is the minimal training-competition environment extracted from the handoff specification. The Halo adapter and LLM data-generation utilities are integration surfaces, not yet end-to-end validated on the Halo 1.3.0 competition image. API keys, when LLM policies are added, must come only from environment variables and must never be committed.

Reward semantics note: a task with a deadline that remains unfinished at episode termination counts as a deadline miss even when no literal expiry event occurred. This closes an early-stopping exploit under the `stalled` end condition; it is a deliberate interpretation of the handoff specification, not a claim about Loxeon semantics.
