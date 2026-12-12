"""L22 tests: deterministic workers, sharded checkpoints, exact resume.

Creator: Billy Fouts. Run `python3 test_dist.py`; every check prints
a PASS line and the run ends with ALL TESTS RAN CLEAN.
"""
import json
import os
import tempfile

from checkpoint import (load_sharded_checkpoint, save_sharded_checkpoint,
                        state_hash, verify_shards)
from shard import make_dataset, partition_indices, shard_dataset
from train_dist import (SimulatedKill, resume_training, train_distributed,
                        train_single)
from worker import AllReduce, DeadlockError, SimulatedWorker


def check(name, condition):
    assert condition, name
    print("PASS " + name)


def main():
    # Deterministic simulated workers: same seed, same data/shards/grads.
    data_a, data_b = make_dataset(), make_dataset()
    shards_a, shards_b = shard_dataset(data_a, 4), shard_dataset(data_b, 4)
    idx = partition_indices(len(data_a), 4)
    flat = sorted(i for shard in idx for i in shard)
    params = [0.1, -0.2, 0.3, 0.05, 0.0]
    grads_a, _ = SimulatedWorker(1, shards_a[1]).compute_gradients(params)
    grads_b, _ = SimulatedWorker(1, shards_b[1]).compute_gradients(params)
    check("deterministic simulated workers",
          data_a == data_b and shards_a == shards_b
          and flat == list(range(len(data_a))) and grads_a == grads_b)

    # Sharded checkpoint verify: checksums pass, tampering is caught.
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt")
        state = {"params": params, "velocity": [0.01] * 5, "step": 25}
        save_sharded_checkpoint(state, ckpt, shards=3)
        loaded = load_sharded_checkpoint(ckpt)
        check("sharded checkpoint verify",
              verify_shards(ckpt) and loaded == state
              and state_hash(loaded) == state_hash(state))
        shard_file = os.path.join(ckpt, "shard-0.json")
        with open(shard_file) as fh:
            record = json.load(fh)
        key = sorted(record["payload"])[0]
        record["payload"][key] = 999 if key == "step" else [9.9] * 5
        with open(shard_file, "w") as fh:
            json.dump(record, fh)
        tampered = not verify_shards(ckpt)
        try:
            load_sharded_checkpoint(ckpt)
            tampered = False
        except ValueError:
            pass
        check("tampered shard checkpoint denied", tampered)

    # Kill mid-run, resume from sharded checkpoint: exact final hash.
    full = train_distributed()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt")
        killed = False
        try:
            train_distributed(kill_at_step=25, checkpoint_dir=ckpt)
        except SimulatedKill:
            killed = True
        resumed = resume_training(ckpt)
        check("kill resume exact hash",
              killed and verify_shards(ckpt)
              and resumed["state_hash"] == full["state_hash"]
              and resumed["params"] == full["params"]
              and resumed["step"] == full["step"])

    # Distributed equivalence with single-process reference training.
    single = train_single()
    max_diff = max(abs(a - b) for a, b in
                   zip(full["params"], single["params"]))
    check("distributed equivalence single process", max_diff <= 1e-9)

    # All-reduce releases with every worker, order-independent.
    barrier = AllReduce(3)
    barrier.arrive(2, [3.0, 6.0], 10)
    barrier.arrive(0, [1.0, 2.0], 10)
    barrier.arrive(1, [2.0, 4.0], 10)
    combined = barrier.wait()
    check("all-reduce no deadlock",
          combined == [2.0, 4.0])

    # A missing worker is detected in bounded rounds, never a hang.
    stuck = AllReduce(3, max_rounds=5)
    stuck.arrive(0, [1.0], 10)
    detected = False
    try:
        stuck.wait()
    except DeadlockError:
        detected = True
    check("missing worker deadlock detected", detected)

    check("loss goes down distributed",
          full["final_loss"] < full["initial_loss"] * 0.1)
    print("ALL TESTS RAN CLEAN")


if __name__ == "__main__":
    main()
