# Distributed Training (iDIRECTOR L22)

Creator: Billy Fouts. Pure-Python distributed/parallel training
core with simulated workers, no network.

- `train_dist.py` — entry point; `train_distributed` runs simulated
  workers with all-reduce gradient sync, `train_single` is the
  single-process reference, `resume_training` continues from a
  checkpoint. Run `python3 train_dist.py` for the JSON demo.
- `worker.py` — `SimulatedWorker` exact shard gradients and the
  bounded `AllReduce` barrier: worker-id-order combination, and a
  missing worker raises `DeadlockError` instead of hanging.
- `shard.py` — deterministic dataset, init, and interleaved
  `partition_indices` / `shard_dataset` data sharding from a seed.
- `checkpoint.py` — sharded checkpoints: state split across shard
  files with SHA-256 checksums, `verify_shards` before load, exact
  `state_hash`; tampered shards are denied.
- Kill/resume: a run killed mid-way (`SimulatedKill`) after writing
  a sharded checkpoint resumes to a final state hash exactly equal
  to the uninterrupted run; distributed params match single-process
  training within 1e-9.
- `test_dist.py` — run `python3 test_dist.py`; prints PASS lines and
  `ALL TESTS RAN CLEAN` covering deterministic simulated workers,
  sharded checkpoint verify, kill resume exact hash, distributed
  equivalence, all-reduce no deadlock, and loss going down.

## Proof — L22 100%

- Creator: **Billy Fouts**
- Built by iDIRECTOR, Test Ladder Level 22 (distributed training): https://blueisbetta.github.io/idirector/
- App verification: Licensed · Studio & Command, Brain Active · NVIDIA, no price shown, Decisions 0.
- Source committed to `BlueIsBetta/idirector` on `main` as commit `65ab825` ("L22 distributed training").
- Run date: 2026-12-12 (America/Chicago).
- Order: "Plan approved. Build now. Build distributed training Ladder L22. Build me a distributed training system with data parallelism, gradient synchronization, checkpointing, fault tolerance and scaling, with tests and a README."
- Result: **PASS** — Finn **APPROVED / RAN CLEAN**; Operator approved on evidence. Decisions stayed 0.
- Provider receipt: nvidia · nvidia/nemotron-3.5-lightning-30b-a3b · fallback: no · 21201ms · 4079 chars · 2026-12-12T18:49:19.996Z
- Director's verdict: APPROVED by Operator (all checks passed) — exactly the six-file distributed training skeleton, entry `train_dist.py`, deterministic simulated workers, data sharding, bounded all-reduce, sharded checkpoints verify, kill resume exact, equivalence, no shell/network; `test_dist.py` PASS lines + ALL TESTS RAN CLEAN; improve: nothing — every check passed.

### Tests (ALL TESTS RAN CLEAN)

- PASS deterministic simulated workers
- PASS sharded checkpoint verify
- PASS tampered shard checkpoint denied
- PASS kill resume exact hash
- PASS distributed equivalence single process
- PASS all-reduce no deadlock
- PASS missing worker deadlock detected
- PASS loss goes down distributed
- ALL TESTS RAN CLEAN

### Artifact

- Bundle: `distributed-training` · Python · entry `train_dist.py` · 6 files
- Bundle digest: `5f2370e2a32d9a1fe5e1571c794c432add702fb719b6021c5c940e8463df928e`
- The passing artifact was also downloaded from the app (21 KB).

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| README.md | 1391 | `06be5c0935a57c18e3d8a6391affa35b73bd718b94417aa750c5b8e6c4eda449` |
| checkpoint.py | 2761 | `29a49d722b1117bea43c7639394500ddea656c8e869d571b34ae0288d88a4d72` |
| shard.py | 1954 | `90d3232c258e3c99dad9735f93ad6ce179b0079401f8fcf956bab2ee4670e68d` |
| test_dist.py | 4079 | `499af2df7496b844ec7e0622fb3c5200679aa4be5a24dfdd284a37e543678252` |
| train_dist.py | 5615 | `c6bcd6e1def0160cae680a66aee18858167d16f477bf9fba3655cf4772d1c825` |
| worker.py | 3132 | `7795794c608db10e3ecba3f173893fefafc46beff3b5bf36f60553a2ed26c67a` |

Note: this README reproduces the delivered README text above and adds this proof section, so its size/hash differ from the delivered manifest row. The other five files are published exactly as delivered in the app's raw delivery, matching the delivered manifest.
