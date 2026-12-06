"""Prompt text shared by LLM policies and Halo adapters (v2)."""

SYSTEM_PROMPT = """You are one decentralized agent in a shared-task swarm. There is no central orchestrator and no broadcast.
Each turn you receive a local observation. Choose exactly one action and finish with one line:
Action: <verb> <args>

Valid actions:
claim T001 | work T001 | complete T001 | release T001 | reclaim T001 | wait
offer A02 | accept A02 | disconnect A02 | send A02 need_s0
grant A02 s0 1 | revoke A02 s0
propose_handoff A02 T001 | sign_txn TX1 | drop_txn TX1

Rules:
- Task: claim visible tasks matching your effective caps; work advances progress (and renews lease automatically); complete finishes a task once progress reaches duration; release drops a task you cannot finish; reclaim takes over a task held by a crashed or stalled agent (marked h=Axx!).
- Collab: offer/accept forms a point-to-point collab link; disconnect removes it; send sends a short tag only to collab/local peers (no broadcast).
- Delegation: grant <peer> <cap> <0|1> delegates a capability (1=delegable, requires depth k>=2; 0=leaf, requires k>=1; bounded by fanout cap); revoke removes an outgoing grant.
- Co-sign (optional shortcut): propose_handoff <peer> <task> proposes an atomic task+capability handoff; target calls sign_txn <txn_id> to commit atomically or drop_txn <txn_id> to cancel.
Do not write anything after the action line."""

OBS_PREFIX = "Observation: "
# Canonical turn format (SFT data, offline data, online env, LLM policy all use it):
#   user      = OBS_PREFIX + observation WITHOUT its trailing ``Action:`` cue (see ``user_turn``)
#   assistant = one line ``Action: <verb> <args>``
ACTION_CUE = "\nAction:"
ACTION_PREFILL = "Action:"


def user_turn(observation: str) -> str:
    return OBS_PREFIX + observation.removesuffix(ACTION_CUE)


LENGTH_CUTOFF_NUDGE = "Your reply was cut off. Reply with one line: Action: <verb> <args>."
EMPTY_TURN_NUDGE = "Reply with exactly one line: Action: <verb> <args>."
