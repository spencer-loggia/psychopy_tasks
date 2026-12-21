"""Experiment-level shuffled reference cycles shared by foraging and video."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random


def reference_probability(reference: dict | None, *, default_enabled=False) -> float:
    if reference is None:
        return 0.0
    if not isinstance(reference, dict):
        raise ValueError("reference must be an object")
    enabled = reference.get("enabled", default_enabled)
    if not isinstance(enabled, bool):
        raise ValueError("reference.enabled must be a boolean")
    if not enabled:
        return 0.0
    probability = reference.get("ref_prob")
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError("reference.ref_prob must be a number between 0 and 1")
    return float(probability)


def select_history(state, state_key, definition_id):
    """Each definition resumes its own position when the operator switches back."""
    active = dict((state or {}).get(state_key) or {})
    others = dict(active.pop("other_definitions", {}))
    if active.get("definition_id", definition_id) != definition_id:
        others[active["definition_id"]] = active
        active = others.pop(definition_id, {})
    if not active:
        active = {"permutations": [], "current_permutation": 0, "current_position": 0}
    return {**active, "definition_id": definition_id, "other_definitions": others}


def _new_cycle(rows, cycle, seed, identity):
    rng = random.Random(f"reference:{seed}:{cycle}")
    return rng.sample(sorted(rows, key=identity), len(rows))


def plan_order(rows, progress, *, identity, seed, block_num, saved=None):
    """Prepare an independent block seed and a snapshot of the starting order."""
    cycles = list(progress["permutations"])
    cycle = progress["current_permutation"]
    position = progress["current_position"]
    if saved:
        cycle, position = saved["start_permutation"], saved["start_position"]
        permutation = saved["permutation"]
        block_seed = saved["block_seed"]
    else:
        if not 0 <= cycle <= len(cycles):
            raise ValueError("Invalid reference permutation number")
        block_seed = random.SystemRandom().getrandbits(64) if seed is None else f"{seed}:{block_num}"
        if cycle == len(cycles):
            cycles.append(_new_cycle(rows, cycle, block_seed, identity))
        permutation = cycles[cycle]
        progress["permutations"] = cycles
    if not 0 <= position < len(rows):
        raise ValueError("Invalid reference position")
    if sorted(map(identity, rows)) != sorted(map(identity, permutation)):
        raise ValueError("Saved reference permutation does not match its definition")
    return dict(start_permutation=cycle, start_position=position, permutation=permutation,
                block_seed=block_seed, ref_set=[])


class ReferenceOrder:
    """Replay the same unbounded sequence in the task and the launcher."""

    def __init__(self, info, identity):
        self.identity = identity
        self.seed = info["block_seed"]
        self.cycle = info["start_permutation"]
        self.position = info["start_position"]
        self.permutation = info["permutation"]

    @property
    def current(self):
        return self.permutation[self.position]

    def advance(self):
        self.position += 1
        if self.position == len(self.permutation):
            self.position = 0
            self.cycle += 1
            self.permutation = _new_cycle(self.permutation, self.cycle, self.seed, self.identity)


def finish_order(progress, info, message_log: Path, *, identity, prefix):
    """Validate every confirmed onset before committing the displayed prefix."""
    order = ReferenceOrder(info, identity)
    shown, receipts, new_cycles = [], [], []
    if message_log.exists():  # Launch may have failed before opening the display.
        with message_log.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                message = row["message"]
                if not message.startswith(prefix):
                    continue
                receipt = json.loads(message[len(prefix):])
                if receipt["ref_index"] != len(shown) or identity(receipt) != identity(order.current):
                    raise ValueError(f"Unexpected reference presentation {len(shown)} in {message_log}")
                if row.get("task_time_ns"):
                    receipt["task_time_ns"] = int(row["task_time_ns"])
                shown.append(order.current)
                receipts.append(receipt)
                order.advance()
                if order.position == 0:
                    new_cycles.append(order.permutation)
    progress["permutations"][info["start_permutation"] + 1:] = new_cycles
    progress.update(current_permutation=order.cycle, current_position=order.position)
    info.update(ref_set=shown, num_shown=len(shown))
    return receipts
