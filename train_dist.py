"""Distributed/parallel training with sharded checkpoints, exact resume.

Creator: Billy Fouts. Pure Python, no network. Simulated workers
each train on a deterministic data shard; gradients are combined by
a bounded all-reduce in worker-id order. A run can be killed mid-way
(SimulatedKill) after writing a sharded checkpoint, then resumed to
a final state bit-identical to the uninterrupted run. Distributed
training is equivalent to single-process training within tolerance.
Run `python3 train_dist.py` for the JSON demo.
"""
import json
import os
import tempfile

from checkpoint import (load_sharded_checkpoint, save_sharded_checkpoint,
                        state_hash, verify_shards)
from shard import CONFIG, initial_params, make_dataset, shard_dataset
from worker import AllReduce, SimulatedWorker

TRAIN_CONFIG = {"workers": 4, "steps": 60, "lr": 0.2, "momentum": 0.9,
                "checkpoint_shards": 3}


class SimulatedKill(RuntimeError):
    """Simulates the training job being killed mid-run."""


def _step(params, velocity, grads, lr, momentum):
    velocity = [momentum * v - lr * g for v, g in zip(velocity, grads)]
    params = [p + v for p, v in zip(params, velocity)]
    return params, velocity


def _loss(params, data):
    total = 0.0
    for x, y in data:
        pred = sum(p * v for p, v in zip(params, x)) + params[-1]
        total += (pred - y) ** 2
    return total / len(data)


def train_single(steps=None, lr=None, momentum=None):
    """Single-process reference training on the full dataset."""
    steps = TRAIN_CONFIG["steps"] if steps is None else steps
    lr = TRAIN_CONFIG["lr"] if lr is None else lr
    momentum = TRAIN_CONFIG["momentum"] if momentum is None else momentum
    data = make_dataset()
    params = initial_params()
    velocity = [0.0] * len(params)
    initial_loss = _loss(params, data)
    worker = SimulatedWorker(0, data)
    for _ in range(steps):
        grads, _ = worker.compute_gradients(params)
        params, velocity = _step(params, velocity, grads, lr, momentum)
    return {"params": params, "velocity": velocity, "step": steps,
            "initial_loss": initial_loss, "final_loss": _loss(params, data)}


def train_distributed(steps=None, workers=None, kill_at_step=None,
                      checkpoint_dir=None, resume_state=None):
    """Simulated distributed training with all-reduce gradient sync.

    With kill_at_step set, a sharded checkpoint is written at that
    step and SimulatedKill is raised. With resume_state set, training
    continues from that exact state to `steps` total steps.
    """
    steps = TRAIN_CONFIG["steps"] if steps is None else steps
    workers = TRAIN_CONFIG["workers"] if workers is None else workers
    lr, momentum = TRAIN_CONFIG["lr"], TRAIN_CONFIG["momentum"]
    data = make_dataset()
    shards = shard_dataset(data, workers)
    pool = [SimulatedWorker(i, shards[i]) for i in range(workers)]
    if resume_state is not None:
        params = list(resume_state["params"])
        velocity = list(resume_state["velocity"])
        start_step = resume_state["step"]
    else:
        params = initial_params()
        velocity = [0.0] * len(params)
        start_step = 0
    initial_loss = _loss(initial_params(), data)
    for step in range(start_step, steps):
        barrier = AllReduce(workers)
        # Simulate out-of-order completion; result must not depend on it.
        for worker in reversed(pool):
            grads, _ = worker.compute_gradients(params)
            barrier.arrive(worker.worker_id, grads, len(worker.shard))
        grads = barrier.wait()
        params, velocity = _step(params, velocity, grads, lr, momentum)
        done = step + 1
        if kill_at_step is not None and done == kill_at_step:
            if checkpoint_dir is not None:
                save_sharded_checkpoint(
                    {"params": params, "velocity": velocity, "step": done},
                    checkpoint_dir,
                    shards=TRAIN_CONFIG["checkpoint_shards"])
            raise SimulatedKill("killed at step %d" % done)
    state = {"params": params, "velocity": velocity, "step": steps}
    return {"params": params, "velocity": velocity, "step": steps,
            "workers": workers, "initial_loss": initial_loss,
            "final_loss": _loss(params, data),
            "state_hash": state_hash(state)}


def resume_training(checkpoint_dir, steps=None, workers=None):
    """Load a verified sharded checkpoint and train to `steps` total."""
    state = load_sharded_checkpoint(checkpoint_dir)
    return train_distributed(steps=steps, workers=workers,
                             resume_state=state)


def demo():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt")
        full = train_distributed()
        single = train_single()
        try:
            train_distributed(kill_at_step=25, checkpoint_dir=ckpt)
        except SimulatedKill:
            pass
        shards_ok = verify_shards(ckpt)
        resumed = resume_training(ckpt)
        max_diff = max(abs(a - b) for a, b in
                       zip(full["params"], single["params"]))
        return {"workers": full["workers"], "steps": full["step"],
                "initial_loss": full["initial_loss"],
                "final_loss": full["final_loss"],
                "equivalence_max_abs_diff": max_diff,
                "shards_verified": shards_ok,
                "resume_exact": resumed["state_hash"] == full["state_hash"],
                "network": "none"}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, sort_keys=True))
