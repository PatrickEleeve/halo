# Env + reward design v2 (Tony-approved 2026-12-05, t50u). Supersedes env-spec action set where they differ.

## Actions (flat verbs, 12-14 max, canonical `Action: <verb> <args>` format)
- Task layer: claim <task> / work <task> / complete <task> / release <task> / reclaim <task> / wait. Lease renew automatic. reclaim = take over task of crashed/stalled holder.
- Collab layer: offer <peer> / accept <peer> / disconnect <peer> / send <peer> <msg_tag>. No ack/cancel/custom scope; messages auto-deliver, expire by msg_ttl. send only along established collab edges or locally visible peers. NO broadcast.
- Delegation (bounded depth, reduced): grant <peer> <cap> <0|1> (last = delegable) / revoke <peer> <cap>. Env auto-fills k = parent_k - 1, default lease x, subj=Id(peer), ek. Fanout cap per node. Ceiling.
- Co-sign (atomic two-party handoff, fixed template, kill-switch): propose_handoff <peer> <task> / sign_txn <txn_id> / drop_txn <txn_id>. Atomic handoff of task + capability transfer. 2-3 party only. OPTIONAL (not a hard prerequisite for any task); benefit = atomic, fewer steps, no permission gap. txn_ttl expiry.
- Observation only (bounded local neighborhood view): local neighbors' capability summary injected into prompt, top-K bounded for 1024 scale.
- Excluded: create/destroy/rebind, allot/reclaim budget, org ops, invoke/freeze/seal.

## Hard prerequisites
1. Scripted/rule teammates support all new primitives (respond to offer, accept, grant, sign_txn; sometimes hand off, crash, hoard) so every decision type is sampled.
2. Generator explicitly builds "scarce key capabilities + fanout cap" scenarios so multi-hop delegation is needed.
3. Central-orchestrator baseline uses same primitives + guards; only decision centralization differs.

## Guards (pure Python, deterministic, structured reason codes)
viol_no_cap (work/complete/grant need covering capability), viol_depth (grant needs d=1 and k>0; depth strictly decreases), viol_fanout, viol_no_link (send/propose only to collab neighbors/visible), viol_txn_invalid (sign/drop only on live txn where self is a party).
Writeup: "simplified Python implementation following Loxeon v1.6 semantics", not the real kernel, no formal-verification claims. loxeon-runtime stays private.

## Reward
- Format error -0.3..-0.5 (online only; offline drops invalid). Guard violation -0.10..-0.15 (monitor gradient share). Same-tick benign claim race -0.01..-0.02. Wait penalty -0.02..-0.03 ONLY if agent idle AND a capability-matching free task is locally visible; otherwise 0.
- Main: per agent, tasks completed per tick within its local subgraph (self + collab neighbors + downstream covered by its grants). Same definition offline and online. Scale invariant; never sums whole team.
- PBRS: bounded Phi(s) (capability coverage of active tasks, claim progress); shaping = Phi(s')-Phi(s). grant/revoke, offer/disconnect, claim/release cycles net 0 (minus step costs). Demand-gated: useless grants/duplicate links don't raise Phi. No positive reward for messages.
- Lookahead by action type in offline scoring: grant/offer/propose_handoff 4-6 steps; claim/work/complete/release/reclaim/revoke 2-3 steps; deterministic fixed-seed rule teammates that respond; no double counting of Phi and completion within window.
- Group construction: drop std==0; then drop bottom 10-15% by spread quantile (no fixed 0.05). ~3 legal alternates per group, tiers: strong heuristic / suboptimal legal / wait or wrong-target.

## CPU Go/No-Go before any Modal spend
1. Exploit-bot check: cooperative heuristic bot must score clearly above all-wait bot and spam bot (offer/grant/revoke + claim/release cycling).
2. argmax coverage: each target primitive is group argmax in >=3-5% of groups; report violation-term gradient share.
3. K7 kill-switch (smoke round): zero-var <=10%, txn completion rate nonzero/stable, format compliance after SFT high; else drop K7.
