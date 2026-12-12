"""Simulated workers and a bounded all-reduce (no real processes).

Creator: Billy Fouts. Pure Python, no network. Workers are simulated
in-process: each holds one data shard and computes exact gradients.
The all-reduce collects gradients in worker-id order regardless of
completion order, and a missing worker raises DeadlockError after a
bounded number of rounds instead of hanging forever.
"""


class DeadlockError(RuntimeError):
    """Raised when an all-reduce barrier can never complete."""


class SimulatedWorker:
    """One simulated training worker holding a single data shard."""

    def __init__(self, worker_id, shard, seed=22):
        self.worker_id = worker_id
        self.shard = shard
        self.seed = seed + worker_id  # deterministic per-worker seed

    def compute_gradients(self, params):
        """Exact mean gradient of MSE loss over this worker's shard."""
        dim = len(params)
        grads = [0.0] * dim
        loss = 0.0
        for x, y in self.shard:
            pred = sum(p * v for p, v in zip(params, x)) + params[-1]
            err = pred - y
            loss += err * err
            for j in range(dim - 1):
                grads[j] += 2.0 * err * x[j]
            grads[-1] += 2.0 * err
        n = max(len(self.shard), 1)
        return [g / n for g in grads], loss / n


class AllReduce:
    """Bounded barrier: releases only when every worker has arrived.

    Arrival order never changes the result (gradients are combined in
    worker-id order, weighted by shard size). If a worker never
    arrives, wait() raises DeadlockError after max_rounds instead of
    blocking forever — no deadlock, ever.
    """

    def __init__(self, workers, max_rounds=100):
        self.workers = workers
        self.max_rounds = max_rounds
        self.arrived = {}

    def arrive(self, worker_id, gradients, shard_size):
        if worker_id in self.arrived:
            raise ValueError("worker %r arrived twice" % (worker_id,))
        self.arrived[worker_id] = (gradients, shard_size)

    def wait(self):
        rounds = 0
        while len(self.arrived) < self.workers:
            rounds += 1
            if rounds > self.max_rounds:
                missing = [w for w in range(self.workers)
                           if w not in self.arrived]
                raise DeadlockError(
                    "all-reduce barrier incomplete; missing workers %r"
                    % (missing,))
        return all_reduce(self.arrived, self.workers)


def all_reduce(grads_by_worker, workers):
    """Weighted mean of per-worker gradients, in worker-id order."""
    if len(grads_by_worker) != workers:
        missing = [w for w in range(workers) if w not in grads_by_worker]
        raise DeadlockError("all-reduce missing workers %r" % (missing,))
    total = sum(size for _, size in grads_by_worker.values())
    dim = len(grads_by_worker[0][0])
    combined = [0.0] * dim
    for worker_id in range(workers):
        grads, size = grads_by_worker[worker_id]
        weight = size / total
        for j in range(dim):
            combined[j] += grads[j] * weight
    return combined
