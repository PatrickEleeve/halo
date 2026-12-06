---
title: Swarm-SelfOrg on Halo 1.3.0
emoji: 🐝
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
fullWidth: true
pinned: false
license: apache-2.0
---

# Zero-Broadcast Decentralized Multi-Agent Self-Organization via Online Env-GRPO on Halo 1.3.0

Interactive HuggingFace Static Space for the WhiteCircle Halo Competition (`ft-hf` + `modal`), featuring:

- **60-FPS HTML5 Canvas Multi-Agent Self-Organization Replay** across `N = 8, 16, 32, 64, 256, 512, 1024` agents (`./traces/trace_N{N}.json`).
- **Interactive SVG Scaling Curve Explorer** showing the full 4-stage Halo 1.3.0 ablation ladder (Base `Qwen3-4B` → SFT `r2` → Offline GRPO `r2-fix` → Self-Play GRPO `r3` → Online Multi-Turn Env-GRPO `r4_online`) against `backoff`, budgeted `central-greedy`, and the `central-unbounded` oracle upper bound (`88.2%` at `N=1,024`), plus `SwarmCodeBench` (`r3_selfplay`, 100% DAG & 81.51% live unit tests at `N=1,024`).
- **SwarmCodeBench Live Generated Code & Unit-Test Inspector** rendering execution-plane Python modules synthesized by the same 4B checkpoint.

- **Team lead:** `@PatrickEleeve`
- **Champion Model:** [`Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online`](https://huggingface.co/Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online)
- **Stage-3 Model:** [`Patrick34811/swarm-selforg-qwen3-4b-grpo-r3`](https://huggingface.co/Patrick34811/swarm-selforg-qwen3-4b-grpo-r3)
- **Datasets:** [`Patrick34811/swarm-selforg-halo-datasets`](https://huggingface.co/datasets/Patrick34811/swarm-selforg-halo-datasets)
- **Code:** [`PatrickEleeve/halo`](https://github.com/PatrickEleeve/halo)
