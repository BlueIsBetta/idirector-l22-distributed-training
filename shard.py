"""Deterministic data sharding for simulated distributed training.

Creator: Billy Fouts. Pure Python, no network. The dataset and the
partition into worker shards are pure functions of a fixed seed, so
every rerun sees exactly the same samples in exactly the same shards.
"""
import random

CONFIG = {"title": "Ladder L22", "seed": 22, "samples": 96,
          "dim": 4, "true_weights": [1.5, -2.0, 0.75, 3.0], "bias": 0.5}


def make_dataset(seed=None, samples=None, dim=None):
    """Deterministic synthetic regression data from a fixed seed."""
    seed = CONFIG["seed"] if seed is None else seed
    samples = CONFIG["samples"] if samples is None else samples
    dim = CONFIG["dim"] if dim is None else dim
    rng = random.Random(seed)
    weights = CONFIG["true_weights"][:dim]
    data = []
    for _ in range(samples):
        x = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        y = sum(w * v for w, v in zip(weights, x)) + CONFIG["bias"]
        data.append((x, y))
    return data


def initial_params(seed=None, dim=None):
    """Deterministic random init: same seed, same params, every run."""
    seed = CONFIG["seed"] if seed is None else seed
    dim = CONFIG["dim"] if dim is None else dim
    rng = random.Random(seed + 1000)
    return [rng.uniform(-0.1, 0.1) for _ in range(dim)] + [0.0]


def partition_indices(count, workers):
    """Interleaved deterministic partition: index i -> worker i % workers.

    Every index lands in exactly one shard and shard sizes differ by
    at most one, so no sample is dropped or double-counted.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    shards = [[] for _ in range(workers)]
    for i in range(count):
        shards[i % workers].append(i)
    return shards


def shard_dataset(data, workers):
    """Split data into one deterministic shard per simulated worker."""
    return [[data[i] for i in idx] for idx in partition_indices(len(data), workers)]
