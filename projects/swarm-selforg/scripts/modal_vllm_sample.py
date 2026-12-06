"""Sample K completions per prompt with vLLM on ONE Modal GPU (offline Halo-image vLLM, no server).

    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET \\
    modal run scripts/modal_vllm_sample.py --prompts data/llm_offline/pilot/prompts.jsonl \\
        --out-dir data/llm_offline/pilot --temps 0.7,1.0,1.2 --k 8

Writes ``completions_T<temp>.jsonl`` (``{"id","texts","finish","n_tokens"}``) and ``sampler_meta.json``.
The model is public, so no Hugging Face secret is needed; weights are cached on a Modal Volume.
Cost guard: function timeout (SAMPLE_TIMEOUT_MIN, default 20) plus a soft wall budget that returns partial results.
"""

import json
import os
import time

import modal

MODEL = os.environ.get("SAMPLE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
VLLM_IMAGE = os.environ.get("SAMPLE_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
TIMEOUT_MIN = int(os.environ.get("SAMPLE_TIMEOUT_MIN", "12"))

app = modal.App("swarm-selforg-llm-offline")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The image has python3 but no bare `python`, which Modal needs to detect the interpreter; and Halo's
    # sitecustomize loads first, hiding Modal's deps, so install the client into the image's own site-packages.
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python")
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp"})
)


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=TIMEOUT_MIN * 60,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def sample(
    prompts: list[dict],
    temps: list[float],
    k: int,
    max_tokens: int,
    top_p: float,
    wall_budget_s: float,
    lora_path: str = "",
) -> dict:
    import subprocess

    t_start = time.time()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print(f"[sampler] loading {MODEL} (lora={lora_path or 'none'}) for {len(prompts)} prompts...", flush=True)
    llm_kwargs = {
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "enable_prefix_caching": True,
        "seed": 0,
    }
    if lora_path:
        llm_kwargs.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(MODEL, **llm_kwargs)
    lora_req = LoRARequest("sft", 1, lora_path) if lora_path else None
    load_s = time.time() - t_start
    print(f"[sampler] model loaded in {load_s:.1f}s", flush=True)
    out: dict = {"model": MODEL, "lora_path": lora_path or None, "image": VLLM_IMAGE, "load_s": round(load_s, 1), "temps": {}}
    try:
        import vllm

        out["vllm_version"] = vllm.__version__
    except ImportError:
        out["vllm_version"] = None
    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=False,
                         capture_output=True, text=True).stdout.strip()
    out["gpu_mem_after_load_mib"] = int(mem.splitlines()[0]) if mem else None
    chunk = 400
    for temp in temps:
        sp = SamplingParams(n=1 if temp == 0 else k, temperature=temp, top_p=top_p, max_tokens=max_tokens)
        rows, gen_tokens, prompt_tokens = [], 0, 0
        t0 = time.time()
        for i in range(0, len(prompts), chunk):
            if time.time() - t_start > wall_budget_s:
                out.setdefault("truncated", []).append({"temp": temp, "done": i})
                break
            batch = prompts[i : i + chunk]
            msgs = [p["messages"] + ([{"role": "assistant", "content": p["prefill"]}] if p.get("prefill") else [])
                    for p in batch]
            has_prefill = any(p.get("prefill") for p in batch)
            results = llm.chat(
                msgs,
                sp,
                use_tqdm=False,
                lora_request=lora_req,
                continue_final_message=has_prefill,
                add_generation_prompt=not has_prefill,
            )
            for p, r in zip(batch, results):
                texts = [p.get("prefill", "") + o.text for o in r.outputs]
                ntok = [len(o.token_ids) for o in r.outputs]
                gen_tokens += sum(ntok)
                prompt_tokens += len(r.prompt_token_ids)
                rows.append({"id": p["id"], "texts": texts, "finish": [o.finish_reason for o in r.outputs],
                             "n_tokens": ntok})
            done_n = len(rows)
            elapsed = time.time() - t0
            rate = done_n / elapsed if elapsed > 0 else 0.0
            eta = (len(prompts) - done_n) / rate if rate > 0 else 0.0
            print(
                f"[sampler T={temp}] {done_n}/{len(prompts)} prompts "
                f"({elapsed:.1f}s elapsed, {rate:.1f} prompts/s, ETA {eta:.0f}s, {gen_tokens} gen tok)",
                flush=True,
            )
        dt = time.time() - t0
        out["temps"][str(temp)] = {
            "rows": rows, "gen_s": round(dt, 2), "gen_tokens": gen_tokens, "prompt_tokens": prompt_tokens,
            "gen_tok_per_s": round(gen_tokens / dt, 1) if dt else None,
            "prompt_tok_per_s": round(prompt_tokens / dt, 1) if dt else None,
            "groups_per_s": round(len(rows) / dt, 2) if dt else None,
        }
    out["total_s"] = round(time.time() - t_start, 1)
    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=False,
                         capture_output=True, text=True).stdout.strip()
    out["gpu_mem_end_mib"] = int(mem.splitlines()[0]) if mem else None
    try:
        hf_vol.commit()
    except Exception as exc:  # noqa: BLE001
        out["volume_commit_error"] = type(exc).__name__
    return out


@app.local_entrypoint()
def main(
    prompts: str,
    out_dir: str,
    temps: str = "1.0",
    k: int = 8,
    max_tokens: int = 48,
    top_p: float = 1.0,
    wall_budget_s: float = 650.0,
    lora_path: str = "",
):
    with open(prompts, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    t0 = time.time()
    res = sample.remote(rows, [float(t) for t in temps.split(",")], k, max_tokens, top_p, wall_budget_s, lora_path)
    os.makedirs(out_dir, exist_ok=True)
    meta = {kk: v for kk, v in res.items() if kk != "temps"}
    meta["client_wall_s"] = round(time.time() - t0, 1)
    meta.update({"k": k, "max_tokens": max_tokens, "top_p": top_p, "n_prompts": len(rows)})
    meta["temps"] = {}
    for temp, info in res["temps"].items():
        with open(os.path.join(out_dir, f"completions_T{temp}.jsonl"), "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in info["rows"])
        meta["temps"][temp] = {kk: v for kk, v in info.items() if kk != "rows"}
    with open(os.path.join(out_dir, "sampler_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta, indent=1))
