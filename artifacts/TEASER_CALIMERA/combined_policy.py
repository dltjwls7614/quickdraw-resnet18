"""Shared state transition for the experimental same-timestep AND policy.

Used by both cached C replay and the final sequential evaluator. `reliable`,
`predicted_class`, `unique_prefix`, and `calimera_stop` may be scalars or NumPy
arrays. CALIMERA's stop recommendation is current-timestep only and is never
latched. `force_stop` implements the mandatory 100% fallback.
"""
import numpy as np


def combined_step(reliable, predicted_class, unique_prefix, calimera_stop,
                  run_length, last_class, required_run, force_stop=False,
                  active=True):
    rel, cls, unique, calstop, run, last, live = np.broadcast_arrays(
        np.asarray(reliable, dtype=bool),
        np.asarray(predicted_class, dtype=np.int64),
        np.asarray(unique_prefix, dtype=bool),
        np.asarray(calimera_stop, dtype=bool),
        np.asarray(run_length, dtype=np.int64),
        np.asarray(last_class, dtype=np.int64),
        np.asarray(active, dtype=bool),
    )
    update = live & unique
    good = update & rel
    new_run = np.where(good, np.where(cls == last, run + 1, 1),
                       np.where(update, 0, run))
    new_last = np.where(good, cls, np.where(update, -1, last))
    stop = live & (((new_run >= int(required_run)) & calstop) | bool(force_stop))
    if stop.ndim == 0:
        return int(new_run), int(new_last), bool(stop)
    return new_run.astype(np.int16), new_last.astype(np.int16), stop
