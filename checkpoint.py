"""Sharded checkpoints with per-shard checksums and exact resume.

Creator: Billy Fouts. Pure Python, no network. Training state
(params, optimizer velocity, step) is split across shard files, each
carrying a SHA-256 checksum of its payload. Loading verifies every
shard before reassembling, so a corrupted or missing shard fails
loudly instead of silently resuming from bad state. JSON float
round-trip is exact in Python, so a resumed run is bit-identical.
"""
import hashlib
import json
import os


def _checksum(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state_hash(state):
    """Exact hash of the full training state (params/velocity/step)."""
    return _checksum(state)


def save_sharded_checkpoint(state, directory, shards=3):
    """Write state split across `shards` checksum-verified files."""
    os.makedirs(directory, exist_ok=True)
    keys = sorted(state.keys())
    buckets = [[] for _ in range(shards)]
    for i, key in enumerate(keys):
        buckets[i % shards].append(key)
    manifest = {"shards": shards, "step": state["step"], "files": []}
    for index, bucket in enumerate(buckets):
        payload = {key: state[key] for key in bucket}
        record = {"shard": index, "payload": payload,
                  "checksum": _checksum(payload)}
        name = "shard-%d.json" % index
        with open(os.path.join(directory, name), "w") as fh:
            json.dump(record, fh, sort_keys=True)
        manifest["files"].append(name)
    with open(os.path.join(directory, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, sort_keys=True)
    return manifest


def verify_shards(directory):
    """True only if every shard file exists and its checksum matches."""
    try:
        with open(os.path.join(directory, "manifest.json")) as fh:
            manifest = json.load(fh)
        for name in manifest["files"]:
            with open(os.path.join(directory, name)) as fh:
                record = json.load(fh)
            if _checksum(record["payload"]) != record["checksum"]:
                return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def load_sharded_checkpoint(directory):
    """Verify all shards, then reassemble the exact training state."""
    if not verify_shards(directory):
        raise ValueError("sharded checkpoint failed verification: %s"
                         % (directory,))
    with open(os.path.join(directory, "manifest.json")) as fh:
        manifest = json.load(fh)
    state = {}
    for name in manifest["files"]:
        with open(os.path.join(directory, name)) as fh:
            state.update(json.load(fh)["payload"])
    return state
