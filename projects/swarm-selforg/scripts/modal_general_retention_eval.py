"""General capability retention benchmark: Base Qwen3-4B vs GRPO r3-selfplay (merged).

Evaluates both models (T=0.0 greedy, max_tokens=512) in ONE Modal H100 run on:
  1. GSM8K (openai/gsm8k test, first 100 problems) — multi-step math reasoning
  2. HumanEval (openai/openai_humaneval, all 164 problems) — Python code generation (unit-tested pass@1)
  3. Action-format leak check — fraction of general responses that leak `Action:` prefix

Usage:
    MODAL_PROFILE=halo modal run scripts/modal_general_retention_eval.py
"""

from __future__ import annotations

import gc
import json
import multiprocessing
import re
import time
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
R3_MODEL = "/mnt/out/grpo/r3_selfplay/merged"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

app = modal.App("swarm-selforg-general-retention")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
)


def _extract_gsm8k_num(text: str) -> str | None:
    m = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    m2 = re.findall(r"\\boxed\{([-+]?[\d,]+(?:\.\d+)?)\}", text)
    if m2:
        return m2[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def _extract_python_code(prompt: str, response: str) -> str:
    # Extract fenced python block if present, else use raw completion
    blocks = re.findall(r"```(?:python)?\n(.*?)```", response, re.DOTALL)
    body = blocks[0] if blocks else response
    if "def " in body:
        return body
    return prompt + body


def _exec_check(code: str, test_code: str, entry_point: str, q: multiprocessing.Queue) -> None:
    try:
        ns: dict = {}
        exec(code, ns)  # noqa: S102
        exec(test_code, ns)  # noqa: S102
        ns["check"](ns[entry_point])
        q.put(True)
    except Exception:  # noqa: BLE001
        q.put(False)


def _run_humaneval_test(code: str, test_code: str, entry_point: str, timeout_s: float = 3.0) -> bool:
    q: multiprocessing.Queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_exec_check, args=(code, test_code, entry_point, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False
    return bool(q.get()) if not q.empty() else False


def _eval_one_model(model_path: str, gsm_rows: list[dict], he_rows: list[dict], tag: str) -> dict:
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.time()
    print(f"[retention {tag}] Loading {model_path}...", flush=True)
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        seed=0,
    )
    sp_gsm = SamplingParams(n=1, temperature=0.0, max_tokens=512)
    sp_he = SamplingParams(n=1, temperature=0.0, max_tokens=512)

    # 1. GSM8K (100 problems)
    gsm_msgs = [
        [
            {"role": "system", "content": "Solve the math problem step by step and end with '#### <final_number>'."},
            {"role": "user", "content": r["question"]},
        ]
        for r in gsm_rows
    ]
    gsm_outs = llm.chat(gsm_msgs, sp_gsm, use_tqdm=False)
    gsm_texts = [o.outputs[0].text for o in gsm_outs]

    # 2. HumanEval (164 problems)
    he_msgs = [
        [
            {"role": "system", "content": "Complete the Python function accurately. Return only valid Python code."},
            {"role": "user", "content": f"Complete this Python function:\n\n```python\n{r['prompt']}```"},
        ]
        for r in he_rows
    ]
    he_outs = llm.chat(he_msgs, sp_he, use_tqdm=False)
    he_texts = [o.outputs[0].text for o in he_outs]

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Grade GSM8K
    gsm_ok = 0
    gsm_leak = 0
    for r, txt in zip(gsm_rows, gsm_texts, strict=True):
        gold = _extract_gsm8k_num(r["answer"])
        pred = _extract_gsm8k_num(txt)
        if pred is not None and gold is not None:
            try:
                if abs(float(pred) - float(gold)) < 1e-6:
                    gsm_ok += 1
            except ValueError:
                pass
        if txt.lstrip().startswith("Action:"):
            gsm_leak += 1

    # Grade HumanEval
    he_ok = 0
    he_leak = 0
    for r, txt in zip(he_rows, he_texts, strict=True):
        if txt.lstrip().startswith("Action:"):
            he_leak += 1
        code = _extract_python_code(r["prompt"], txt)
        if _run_humaneval_test(code, r["test"], r["entry_point"]):
            he_ok += 1

    dt = round(time.time() - t0, 1)
    res = {
        "model": tag,
        "gsm8k_n": len(gsm_rows),
        "gsm8k_acc": round(gsm_ok / len(gsm_rows), 4),
        "gsm8k_action_leak": round(gsm_leak / len(gsm_rows), 4),
        "gsm8k_avg_chars": round(sum(len(t) for t in gsm_texts) / len(gsm_texts), 1),
        "humaneval_n": len(he_rows),
        "humaneval_pass1": round(he_ok / len(he_rows), 4),
        "humaneval_action_leak": round(he_leak / len(he_rows), 4),
        "humaneval_avg_chars": round(sum(len(t) for t in he_texts) / len(he_texts), 1),
        "elapsed_s": dt,
        "sample_gsm8k_0": gsm_texts[0][:240],
        "sample_humaneval_0": he_texts[0][:240],
    }
    print(f"[retention {tag}] {json.dumps(res, indent=1)}", flush=True)
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=600,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def run_retention_eval() -> dict:
    from datasets import load_dataset

    t0 = time.time()
    print("[retention] Loading GSM8K (100) and HumanEval (164) from HF...", flush=True)
    gsm = list(load_dataset("openai/gsm8k", "main", split="test").select(range(100)))
    he = list(load_dataset("openai/openai_humaneval", split="test"))
    hf_vol.commit()

    base_res = _eval_one_model(BASE_MODEL, gsm, he, "base_qwen3_4b")
    r3_res = _eval_one_model(R3_MODEL, gsm, he, "grpo_r3_selfplay")
    total_s = round(time.time() - t0, 1)
    est_usd = round(total_s / 3600.0 * 4.74, 2)
    return {"total_s": total_s, "est_usd": est_usd, "base": base_res, "grpo_r3_selfplay": r3_res}


@app.local_entrypoint()
def main(out_path: str = "data/grpo_r3_selfplay/general_retention.json"):
    res = run_retention_eval.remote()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(f"Saved retention eval to {p} (total_s={res['total_s']}s, ~${res['est_usd']})")
