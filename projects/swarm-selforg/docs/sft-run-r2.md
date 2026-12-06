# SFT run r2 (Qwen3-4B-Instruct-2507, LoRA r64) - local review result

Data: review/sft-fixes regeneration (7925 train / 400 eval rows, seeds 0..885 / 100000..100058).
Config: `configs/halo/sft-qwen3-4b-instruct-2507.yaml` (lr 1e-4 cosine, 2 epochs, bs 8x2, max_length 1024, completions-only loss).
Run: 992 steps, ~16.7 min on 1xH100 (~1.0 s/step). Loss: ~2.8 (step 10) -> 0.27 (30) -> 0.16 (50-100) -> 0.107 (200-500) -> 0.082 (500-800) -> 0.07 (800-992).
Adapter: Modal volume `swarm-selforg-sft`, path `r2/final` (also `r2/model/checkpoint-900|992`). Not uploaded anywhere.

| (vLLM, k=8, T=1.0, `Action:` prefill) | base | SFT |
|---|---:|---:|
| 400-row eval: invalid rate | 3.4% | 0.2% |
| 400-row eval: exact match vs label | 14.8% | 63.3% |
| 400-row eval: verb match | 21.0% | 70.6% |
| 400-row eval: unique actions / group | 1.37 | 2.41 |
| 100 offline states (seeds >= 200000): invalid | 3.75% | 0.25% |
| unique actions / group | 1.30 | 2.31 |
| single-action groups | 74% | 37% |
| LLM-only zero-variance groups | 81% | 43% |
| mean offline v2_local reward (valid samples) | -0.0037 | +0.0117 |
| denied first action | 51.7% | 9.8% |
