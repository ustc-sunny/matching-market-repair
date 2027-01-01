"""Restore a checkpoint without sharing mutable state."""

from replay import ctrl


def loadcp(rec):
    import copy

    cp = copy.deepcopy(rec["after"])
    for e, k in cp["ledger"].items():
        for field in ("raw", "plan", "mon"):
            k[field] = tuple(k[field])
    return {e: ctrl.Edge(**k) for e, k in cp["ledger"].items()}, cp["offset"]
