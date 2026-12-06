# Round-3 review notes (review/round3-fixes)

Verdict: round-3 L1/L2/L3/L6 fixes verified; numbers reproduce bit-for-bit across two runs (only ms/tick differs).
Not blocking N=8-32 data sampling. Three caveats for any *claim* built on the CPU checks:

1. **Central-vs-decentralized crossover is a budget artifact.** `central-greedy` (12 assignments/tick, view 48) collapses
   at N>=256, but the same dispatcher with budget=view=N gets 0.96 (N=256) / 0.91 (N=1024) while `backoff` gets 0.46 / 0.37.
   Budget sweep (scarce_cap, 3 seeds, h=60): N=256: 12->0.18, 24->0.32, 48->0.73, 256->0.96; N=1024: 12->0.07, 48->0.19, 1024->0.93.
   Table 2 now has a `central-unbounded` column.
2. **N=32 seeds 0/1 are the worst two of 20 for `backoff`** (0.47/0.32 vs mean 0.65, sd 0.16). Table 2 now uses 8 seeds for N<=32
   and reports sd/min/max. Root cause of the bad seeds: the single root task T000 (deadline 14, gates 4 dependents + a 7-task cascade) was
   claimed t1, holder crashed t3, reclaimed only t7 (stall latency), then released t9 when a leased grant expired mid-task
   (heuristic never renews grants), re-claimed t12, finished work at t14 = deadline -> expired before `complete`.
3. **L5 "above median" is partly lookahead-masked.** The fixed continuation policy performs many verbs one tick later, so
   "do now" == `wait` exactly (hoarding->release 60%, can_handoff->propose_handoff 63%, offer->accept 42%). Table 3b now has a
   `== wait` column. Low `release`/`revoke` coverage is therefore mostly not a reward defect: net value of those verbs is
   +0.008 (potential) - 0.006 (cycle cost) = +0.002, below the noise of other verbs.

Other observations (no change made): `_dispersion` is static in (agent, task) (tick rehash only in the conflict fallback);
priority is no longer used in board/heuristic ordering (33% of tasks have priority 2-3; still printed as `p=` on the board);
urgency buckets are coarse (<=4, <=12, else) so ordering inside the 5-12 tick bucket is random.
