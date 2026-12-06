# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@PatrickEleeve`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `Qwen/Qwen3-4B-Instruct-2507` with **Halo 1.3.0** (`offline.py` GRPO + SFT) to enable zero-broadcast, decentralized multi-agent self-organization under partial observability, dynamic peer-mesh formation, capability lending (`grant`), and 5% node crashes. Using a three-stage pipeline—heuristic SFT warm-start (`r2`), Offline GRPO with stabilized KL and format retention (`r2-fix`, `kl_beta=0.08`, `--keep-invalid` with `-0.08` penalty), and Iterative Self-Play On-Policy GRPO (`r3_selfplay`) gated by a 4-point reward-hacking audit and potential-based reward shaping (`v2_local`)—we raised unseen-seed `N=64/256` multi-agent DAG completion from **4.75% (base)** to **59.80% (12.6x)** while preserving general reasoning and coding abilities. Because the control grammar is gated by an `Action:` assistant prefill, the same merged 4B weights act as both a decentralized coordination control plane and a general Python execution plane with 0.0% format leakage.

## Result

Headline metric: **59.80%** vs **4.75%** base `Qwen/Qwen3-4B-Instruct-2507` (**+55.05 pp / 12.6x**) unseen-seed multi-agent DAG task completion across 20 disjoint `900000+` episodes (1× H100, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `bfloat16`, `max_model_len=4096`, `temperature=0.0`, `max_tokens=24`, `p_crash=0.05`, `max_ticks=60`):

- `train_fam N=64` (10 unseen eps, `900000..900009`): **5.62% -> 73.30%** (+67.68 pp; 9/10 wins vs decentralized `backoff` `p=0.0215`, 10/10 vs `greedy` `p=0.0020`)
- `train_fam N=256` (10 unseen eps, `901000..901009`, 4x unseen scale): **3.88% -> 46.30%** (+42.42 pp; 10/10 wins vs `backoff`, `greedy`, and budgeted `central-greedy` `p=0.0020`)
- `GSM8K` general retention (100 test problems, no `Action:` prefill): **93.0% -> 95.0%** (+2.0 pp, 0.0% format leak)
- `HumanEval` general retention (164 Python `pass@1`, no `Action:` prefill): **86.6% -> 84.1%** (-2.4 pp, 0.0% format leak)
- Additional zero-shot 16x scaling check (`train_fam N=1024`, 3 eps `701000..701002`): **37.3%** (vs `30.7%` `backoff`, `20.4%` `greedy`, `3.3%` budgeted `central-greedy` [11.4x]; `central-unbounded` upper bound `88.2%`; `0.0016%` parse errors across 184,320 actions).

## How to reproduce

```bash
python3 projects/swarm-selforg/scripts/run_submission_eval.py --model PatrickPan2798/swarm-selforg-qwen3-4b-grpo-r3 --suite standard --seed-offset 0
```

Runs on 1× H100 (or any 16+ GB GPU with vLLM) on the unmodified public Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) with zero extra pip installs (~4 minutes for the fine-tuned model; ~14 minutes for the base model via `--model Qwen/Qwen3-4B-Instruct-2507`). Full end-to-end training recipes on Modal H100 are in `projects/swarm-selforg/scripts/modal_selfplay_collect_sample.py` and `modal_offline_grpo.py` (using `projects/swarm-selforg/configs/halo/offline-grpo-qwen3-4b-instruct-2507.yaml`).

## What it builds on

- White Circle Halo v1.3.0 (`https://github.com/whitecircle/halo`)
- `Qwen/Qwen3-4B-Instruct-2507` (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`)

## Limits

- `central-greedy` models a realistic budgeted central coordinator (12 actions/tick, 48-task view); an idealized `central-unbounded` oracle (`budget=view=N`) remains an upper bound (`88.2%` at `N=1024`).
- On `held_out N=32` unseen topologies (`903000..903011`), GRPO r3 beats `greedy` (`38.5%` vs `29.1%`, `p=0.0020`) and ties decentralized `backoff` (`40.0%`).
- `HumanEval` shows a minor `-2.4 pp` shift (`86.6% -> 84.1%`) while `GSM8K` improves `+2.0 pp` (`93.0% -> 95.0%`).

## Acknowledgment

- Rules read and accepted by: @PatrickEleeve, 2026-12-06
