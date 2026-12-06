"""Sample K completions per prompt with plain vLLM on one local GPU (no Modal, no Halo, no swarm_selforg import).

    pip install vllm        # any recent release; tested path is the Halo vLLM image (vllm 0.32.0)
    python scripts/sample_vllm.py --prompts data/llm_offline/run1/prompts.jsonl \\
        --out-dir data/llm_offline/run1 --num-groups 4000 --temps 1.0 --k 8 \\
        --model Qwen/Qwen3-4B-Instruct-2507

Input : prompts.jsonl from ``python -m swarm_selforg.data.llm_offline collect`` (``{"id","messages"}``).
Output: ``completions_T<temp>.jsonl`` (``{"id","texts","finish","n_tokens"}``) and ``sampler_meta.json``.
The file is resumable: ids already present in the output are skipped (re-run after a preemption).
Then, on any CPU box with swarm-selforg installed:
    python -m swarm_selforg.data.llm_offline score --states <dir>/states.pkl \\
        --completions <dir>/completions_T1.0.jsonl --out data/offline_grpo_llm.jsonl --stats <dir>/stats.json
"""

from __future__ import annotations

import argparse
import json
import os
import time


def sample_prompts(prompts, *, model, temps, k, max_tokens, top_p, out_dir, max_model_len=4096,
                   gpu_memory_utilization=0.90, chunk=400, wall_budget_s=None, seed=0, dtype="bfloat16"):
    from vllm import LLM, SamplingParams

    t_start = time.time()
    llm = LLM(model, dtype=dtype, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
              enable_prefix_caching=True, seed=seed)
    meta = {"model": model, "load_s": round(time.time() - t_start, 1), "k": k, "max_tokens": max_tokens,
            "top_p": top_p, "n_prompts": len(prompts), "temps": {}}
    try:
        import vllm

        meta["vllm_version"] = vllm.__version__
    except ImportError:
        pass
    os.makedirs(out_dir, exist_ok=True)
    for temp in temps:
        path = os.path.join(out_dir, f"completions_T{temp}.jsonl")
        done_ids = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                done_ids = {json.loads(line)["id"] for line in fh if line.strip()}
        todo = [p for p in prompts if p["id"] not in done_ids]
        sp = SamplingParams(n=1 if temp == 0 else k, temperature=temp, top_p=top_p, max_tokens=max_tokens)
        gen_tokens = prompt_tokens = groups = 0
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as fh:
            for i in range(0, len(todo), chunk):
                if wall_budget_s and time.time() - t_start > wall_budget_s:
                    meta.setdefault("stopped_early", []).append({"temp": temp, "done_this_run": groups})
                    break
                batch = todo[i : i + chunk]
                # ``prefill`` (e.g. "Action:") continues the assistant turn; the stored text includes it.
                msgs = [p["messages"] + ([{"role": "assistant", "content": p["prefill"]}] if p.get("prefill") else [])
                        for p in batch]
                has_prefill = any(p.get("prefill") for p in batch)
                results = llm.chat(msgs, sp, use_tqdm=False, continue_final_message=has_prefill,
                                   add_generation_prompt=not has_prefill)
                for p, r in zip(batch, results):
                    ntok = [len(o.token_ids) for o in r.outputs]
                    gen_tokens += sum(ntok)
                    prompt_tokens += len(r.prompt_token_ids)
                    groups += 1
                    fh.write(json.dumps({"id": p["id"], "texts": [p.get("prefill", "") + o.text for o in r.outputs],
                                         "finish": [o.finish_reason for o in r.outputs], "n_tokens": ntok},
                                        sort_keys=True) + "\n")
                fh.flush()
        dt = max(time.time() - t0, 1e-9)
        meta["temps"][str(temp)] = {"groups_this_run": groups, "skipped_existing": len(done_ids), "gen_s": round(dt, 2),
                                    "gen_tokens": gen_tokens, "prompt_tokens": prompt_tokens,
                                    "gen_tok_per_s": round(gen_tokens / dt, 1), "groups_per_s": round(groups / dt, 2)}
    meta["total_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(out_dir, "sampler_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--num-groups", type=int, default=None, help="use only the first N prompts")
    ap.add_argument("--temps", default="1.0", help="comma-separated sampling temperatures (0 = greedy, n=1)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--wall-budget-s", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    with open(args.prompts, encoding="utf-8") as fh:
        prompts = [json.loads(line) for line in fh if line.strip()]
    if args.num_groups is not None:
        prompts = prompts[: args.num_groups]
    meta = sample_prompts(prompts, model=args.model, temps=[float(t) for t in args.temps.split(",")], k=args.k,
                          max_tokens=args.max_tokens, top_p=args.top_p, out_dir=args.out_dir,
                          max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                          wall_budget_s=args.wall_budget_s, seed=args.seed)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
