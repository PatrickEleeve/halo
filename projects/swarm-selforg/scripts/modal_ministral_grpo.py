"""Stage 2 for `ft-mistral`: Self-Play Collect + v2_local Score + Halo 1.3.0 Offline GRPO + Merge.

Runs end-to-end on Modal 1xH100:
  1. On-policy self-play collection + k=8 sampling from `/mnt/out/ministral8b/sft/merged`
     across N=8/16/32/64 (disjoint seeds 860000+), scored with `v2_local` PBRS (`--keep-invalid`,
     `-0.08` format penalty, `v2_cap_cover_use_gated=True`, `meta` stripped for Halo Arrow loader)
  2. Halo 1.3.0 `offline.py` GRPO (`kl_beta=0.08`, 160 steps, LoRA on language tower)
  3. Lossless `AutoModelForImageTextToText` LoRA merge -> `/mnt/out/ministral8b/grpo/merged`

Usage:
    MODAL_PROFILE=halo PYTHONPATH=src modal run projects/swarm-selforg/scripts/modal_ministral_grpo.py
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SFT_MERGED = "/mnt/out/ministral8b/sft/merged"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-ministral-grpo")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("swarm_selforg")
)

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "HF_HOME": "/mnt/hf",
            "TMPDIR": "/tmp",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(
        REPO_ROOT / "configs" / "halo" / "offline-grpo-ministral3-8b.yaml",
        remote_path="/root/offline-grpo-ministral3-8b.yaml",
    )
)


@app.function(
    image=vllm_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1800,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def collect_and_score_selfplay(
    model_path: str = SFT_MERGED,
    n_target: int = 2400,
    seed_start: int = 860_000,
    k: int = 8,
) -> dict:
    import shutil
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rng import rng
    from swarm_selforg.core.types import EnvConfig
    from swarm_selforg.data.decision_types import DEFAULT_TYPE_WEIGHTS, decision_tags, primary_type
    from swarm_selforg.data.llm_offline import score_states
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.families import TRAIN_FAMILIES
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.policies.heuristic import DEFAULT_TEAMMATE_MIX, mix_policy_names
    from swarm_selforg.reward.shaping import ShapingCfg
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    local_model = "/tmp/ministral_sft_merged"
    if not Path(local_model).exists():
        print(f"[ministral-sp] Staging {model_path} -> {local_model} (local NVMe)...", flush=True)
        shutil.copytree(model_path, local_model)
        print(f"[ministral-sp] Staged in {time.time() - t0:.1f}s", flush=True)
    print(f"[ministral-sp] Loading vLLM {local_model}...", flush=True)
    llm = LLM(
        local_model,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=512,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        max_num_batched_tokens=32768,
        limit_mm_per_prompt={"image": 0},
        config_format="hf",
        load_format="safetensors",
        tokenizer_mode="hf",
        seed=0,
    )
    print(f"[ministral-sp] Model loaded in {time.time() - t0:.1f}s", flush=True)

    specs: list[dict] = []
    plan = [(8, 2, 0), (16, 3, 1000), (32, 3, 2000), (64, 1, 3000)]
    for n_agents, per_fam, off in plan:
        idx = 0
        for fam in TRAIN_FAMILIES:
            for _ in range(per_fam):
                specs.append({"N": n_agents, "family": fam, "seed": seed_start + off + idx})
                idx += 1

    envs, obs_list, done_flags, teammate_maps = [], [], [], []
    for s in specs:
        sc = generate(TaskGenConfig(family=s["family"], n_agents=s["N"], p_crash=0.05), s["seed"])
        env = SwarmEnv(EnvConfig(max_ticks=60))
        obs = env.reset_scenario(sc)
        envs.append(env)
        obs_list.append(obs)
        done_flags.append(False)
        teammate_maps.append(mix_policy_names(sorted(env.world.agents), DEFAULT_TEAMMATE_MIX, s["seed"]))

    sp_roll = SamplingParams(n=1, temperature=0.2, max_tokens=24, stop=["\n"])
    cap_per_type = {t: max(1, int(round(n_target * w * 1.4))) for t, w in DEFAULT_TYPE_WEIGHTS.items()}
    reservoir: dict[str, list] = {t: [] for t in DEFAULT_TYPE_WEIGHTS}
    seen_per_type: Counter[str] = Counter()
    r = rng(seed_start, "ministral_sp")
    sample_ticks = set(range(1, 56, 2))

    for tick in range(60):
        msgs, mapping = [], []
        for idx, env in enumerate(envs):
            if done_flags[idx]:
                continue
            world = env.world
            for aid in sorted(world.agents):
                ag = world.agents[aid]
                if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > tick):
                    continue
                if tick in sample_ticks:
                    tags = decision_tags(world, aid)
                    ptype = primary_type(tags)
                    if ptype in cap_per_type:
                        seen_per_type[ptype] += 1
                        cap = cap_per_type[ptype]
                        buf = reservoir[ptype]
                        if len(buf) < cap or r.random() < cap / seen_per_type[ptype]:
                            item = {
                                "snapshot": env.snapshot(),
                                "agent": aid,
                                "obs": obs_list[idx][aid],
                                "family": specs[idx]["family"],
                                "seed": specs[idx]["seed"],
                                "tick": tick,
                                "type": ptype,
                                "mix": teammate_maps[idx],
                            }
                            if len(buf) < cap:
                                buf.append(item)
                            else:
                                buf[r.randrange(cap)] = item
                msgs.append(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_turn(obs_list[idx][aid])},
                        {"role": "assistant", "content": ACTION_PREFILL},
                    ]
                )
                mapping.append((idx, aid))
        if not msgs:
            break
        outs = llm.chat(msgs, sp_roll, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
        if (tick + 1) % 15 == 0 or tick == 0:
            print(f"[ministral-sp] rollout tick {tick + 1:02d}/60 | batch={len(msgs)} | elapsed={time.time() - t0:.1f}s", flush=True)
        per_env_acts: dict[int, dict[str, str]] = {}
        for (idx, aid), out in zip(mapping, outs, strict=True):
            raw = (ACTION_PREFILL + out.outputs[0].text).strip()
            per_env_acts.setdefault(idx, {})[aid] = raw.splitlines()[0] if raw else ""
        for idx, env in enumerate(envs):
            if done_flags[idx]:
                continue
            obs, _res, done, _info = env.step(per_env_acts.get(idx, {}))
            obs_list[idx] = obs
            done_flags[idx] = done

    selected = []
    for ptype, w in DEFAULT_TYPE_WEIGHTS.items():
        buf = reservoir[ptype]
        r.shuffle(buf)
        selected.extend(buf[: max(1, int(round(n_target * w)))])
    r.shuffle(selected)
    print(f"[ministral-sp] Collected {len(selected)} stratified states in {time.time() - t0:.1f}s", flush=True)

    # Sample k=8 completions per state
    sp_k = SamplingParams(n=k, temperature=1.0, max_tokens=48, stop=["\n"])
    sample_msgs = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_turn(it["obs"])},
            {"role": "assistant", "content": ACTION_PREFILL},
        ]
        for it in selected
    ]
    k_outs = llm.chat(sample_msgs, sp_k, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
    del llm

    for i, it in enumerate(selected):
        it["id"] = i
    completions_map = {
        it["id"]: {
            "texts": [
                (ACTION_PREFILL + o.text).strip().splitlines()[0] if (ACTION_PREFILL + o.text).strip() else ""
                for o in out.outputs
            ],
            "finish": [o.finish_reason for o in out.outputs],
            "n_tokens": [len(o.token_ids) for o in out.outputs],
        }
        for it, out in zip(selected, k_outs, strict=True)
    }

    rows, stats = score_states(
        selected,
        completions_map,
        rule="v2_local",
        probe_k=3,
        n_alt=2,
        drop_invalid=False,
        shaping=ShapingCfg(v2_cap_cover_use_gated=True),
    )

    out_dir = Path("/mnt/out/ministral8b/grpo")
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = out_dir / "train.jsonl"
    with clean_path.open("w", encoding="utf-8") as f:
        for row in rows:
            # Strip `meta` to avoid Halo Arrow mixed-null schema errors
            f.write(json.dumps({"prompt": row["prompt"], "completions": row["completions"], "rewards": row["rewards"]}) + "\n")
    (out_dir / "score_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    sft_vol.commit()
    print(f"[ministral-sp] Wrote {len(rows)} clean GRPO groups -> {clean_path} in {time.time() - t0:.1f}s", flush=True)
    return {"groups": len(rows), "stats": stats, "elapsed_s": round(time.time() - t0, 1)}


@app.function(
    image=train_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def train_and_merge_grpo() -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    out_dir = Path("/mnt/out/ministral8b/grpo/model")
    final_dir = Path("/mnt/out/ministral8b/grpo/final")
    merged_dir = Path("/mnt/out/ministral8b/grpo/merged")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/workspace/scripts/training/grpo/offline.py",
        "/root/offline-grpo-ministral3-8b.yaml",
        f"--output_dir={out_dir}",
    ]
    print(f"[ministral-grpo] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)

    adapter_src = out_dir
    if not (adapter_src / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        assert ckpts, f"No adapter found in {out_dir}"
        adapter_src = ckpts[-1]

    print(f"[ministral-grpo] Merging LoRA adapter from {adapter_src} -> {merged_dir} ...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(SFT_MERGED, torch_dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, str(adapter_src))
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    proc = AutoProcessor.from_pretrained(SFT_MERGED)
    proc.save_pretrained(str(merged_dir))
    sft_vol.commit()

    elapsed = round(time.time() - t0, 1)
    print(f"[ministral-grpo] DONE & merged in {elapsed}s -> {merged_dir}", flush=True)
    return {"elapsed_s": elapsed, "merged_dir": str(merged_dir), "final_dir": str(final_dir)}


@app.local_entrypoint()
def main(skip_collect: bool = False) -> None:
    if not skip_collect:
        c_res = collect_and_score_selfplay.remote()
        print("COLLECT RESULT:", json.dumps(c_res, indent=2))
    t_res = train_and_merge_grpo.remote()
    print("GRPO RESULT:", json.dumps(t_res, indent=2))
