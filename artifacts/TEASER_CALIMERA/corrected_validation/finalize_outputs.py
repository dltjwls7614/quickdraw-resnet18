#!/usr/bin/env python3
"""Finalize selected C-only control metrics and SHA manifest from saved rows/cache."""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np

DEST = Path(__file__).resolve().parent
HERE = DEST.parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from run_corrected_validation import load_cache, atomic_json


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    selection = json.loads((DEST / 'selection.json').read_text())
    cache = load_cache(); ids = np.load(HERE / 'output/split_ids.npz'); C = ids['C']
    lookup = {int(v): i for i, v in enumerate(cache['ids'])}
    ix = np.asarray([lookup[int(c)*2500 + int(local)] for c, local in C])
    prob = cache['probabilities'][ix]; prefix = cache['prefix'][ix]; y = cache['labels'][ix]
    conf = prob.max(2); pred = prob.argmax(2); threshold = selection['matched_accuracy_fixed_control_C_only']['threshold']
    hit = conf >= threshold; steps = np.where(hit.any(1), hit.argmax(1)+1, 10).astype(np.int16)
    correct = float(np.mean(pred[np.arange(len(y)), steps-1] == y))
    ear = float(np.mean(steps)/10)
    unique = np.ones_like(prefix, dtype=bool); unique[:, 1:] = prefix[:, 1:] != prefix[:, :-1]
    calls_at_t = np.cumsum(unique, axis=1)
    calls = float(np.mean(calls_at_t[np.arange(len(y)), steps-1]))
    ctrl = selection['matched_accuracy_fixed_control_C_only']
    ctrl.update({'Stopping Accuracy': correct, 'Mean Earliness': ear,
        'Mean CNN forward count': calls, 'CNN cumulative MACs': calls*148056064,
        'Accuracy x (1-Earliness) harmonic mean': 2*correct*(1-ear)/(correct+1-ear),
        'stopping_timestep_counts': np.bincount(steps, minlength=11)[1:11].tolist()})
    atomic_json(DEST / 'selection.json', selection)
    frozen = {'validation_only': True, 'official_test_run': False,
        'source_selection': str((DEST/'selection.json').relative_to(HERE)),
        'accuracy_target_C': selection['accuracy_target']['value'],
        'policy': 'experimental TEASER+CALIMERA same-timestep AND',
        'gamma': int(selection['selected_primary']['gamma']), 'v': int(selection['selected_primary']['v']),
        'alpha': float(selection['selected_primary']['alpha']),
        'matched_accuracy_fixed_threshold_C_only': threshold,
        'test_reexecution_authorized': False}
    atomic_json(DEST / 'selected_settings.json', frozen)
    report = ['# Corrected combined-policy validation selection', '',
      'This C-split selection was performed after the official test results had already been observed and the validation implementation bug was found. It is explicitly a post-test-observation validation code correction. Only the existing validation C cache and fitted SVM/KernelRidge models were used. No test data, retraining, or cache generation was used.', '',
      'The combination is experimental same-timestep AND logic, not an official method from either paper.', '',
      f"Target: fixed-0.90 C accuracy = {selection['accuracy_target']['value']:.3%}. The original grid contained {selection['candidate_count']} candidates; {selection['eligible_count']} met the target.", '',
      f"Primary selection: `{frozen['policy']}`, gamma={frozen['gamma']}, v={frozen['v']}, alpha={frozen['alpha']:g}; C accuracy {float(selection['selected_primary']['Stopping Accuracy']):.3%}, mean earliness {float(selection['selected_primary']['Mean Earliness']):.3%}, mean CNN forwards {float(selection['selected_primary']['Mean CNN forward count']):.5f}, CNN MACs/sketch {float(selection['selected_primary']['CNN cumulative MACs']):.0f}.", '',
      f"C matched-accuracy fixed control: threshold {threshold:.12f}, accuracy {correct:.3%}, earliness {ear:.3%}, mean CNN forwards {calls:.5f}, CNN MACs/sketch {calls*148056064:.0f}.", '',
      f"Auxiliary maximum harmonic mean only: `{selection['best_harmonic_mean_auxiliary_only']['name']}`, accuracy {float(selection['best_harmonic_mean_auxiliary_only']['Stopping Accuracy']):.3%}, earliness {float(selection['best_harmonic_mean_auxiliary_only']['Mean Earliness']):.3%}, harmonic mean {float(selection['best_harmonic_mean_auxiliary_only']['Accuracy x (1-Earliness) harmonic mean']):.6f}. This does not replace the primary selection.", '',
      'The complete 90-row table is `all_90_candidates.csv`; assertions and regression cases are recorded in `checks.json`. The former combined selection and matched threshold are preserved as invalid history in `invalidated_previous_selection.json`. The prior frozen test settings were not overwritten, and no official test was rerun.', '']
    tmp=DEST/'results.md.tmp'; tmp.write_text('\n'.join(report)); os.replace(tmp, DEST/'results.md')
    manifest = json.loads((DEST/'sha256.json').read_text())
    for stale in ['selection.json', 'checks.json', 'all_90_candidates.csv', 'results.md']:
        manifest.pop(stale, None)
    for p in [HERE/'combined_policy.py', HERE/'continue_validation.py', HERE/'formal_test_runner.py',
              HERE/'combination_checks.py', Path(__file__), DEST/'selected_settings.json', DEST/'results.md']:
        manifest[str(p.relative_to(HERE))] = sha(p)
    for p in [DEST/'selection.json', DEST/'checks.json', DEST/'all_90_candidates.csv']:
        manifest[str(p.relative_to(HERE))] = sha(p)
    atomic_json(DEST/'sha256.json', manifest)
    print(json.dumps({'selected': frozen, 'matched_fixed_control': ctrl}, indent=2))


if __name__ == '__main__': main()
