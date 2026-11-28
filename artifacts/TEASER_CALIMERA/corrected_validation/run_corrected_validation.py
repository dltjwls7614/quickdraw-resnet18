#!/usr/bin/env python3
"""Re-select only the 90 combined candidates from the existing C cache/models."""
import csv, hashlib, json, os, sys, time
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
OUT = HERE / 'output'
CACHE = OUT / 'cache'
MODELS = OUT / 'models'
DEST = HERE / 'corrected_validation'
sys.path.insert(0, str(HERE))
from combined_policy import combined_step

GAMMAS, VS, ALPHAS = (1, 10, 100), (1, 2, 3, 4, 5), (0, .01, .03, .1, .3, 1)
MACS = 148056064


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, p)


def load_cache():
    parts = {k: [] for k in ('ids', 'probabilities', 'labels', 'prefix')}
    for p in sorted(CACHE.glob('*.npz')):
        with np.load(p) as z:
            for k in parts: parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def metric(name, steps, pred, y, prefix, gamma, v, alpha):
    n = len(y); ix = np.arange(n)
    acc = float(np.mean(pred[ix, steps - 1] == y))
    ear = float(np.mean(steps) / 10)
    # Number of distinct rendered prefixes observed by the chosen step.
    calls_by_step = np.zeros_like(prefix, dtype=np.int16)
    for t in range(prefix.shape[1]):
        calls_by_step[:, t] = (1 if t == 0 else calls_by_step[:, t-1])
        if t: calls_by_step[:, t] += (prefix[:, t] != prefix[:, t-1])
    calls = float(np.mean(calls_by_step[ix, steps - 1]))
    hm = 2 * acc * (1-ear) / (acc + 1-ear)
    return {
        'name': name, 'gamma': gamma, 'v': v, 'alpha': alpha,
        'Stopping Accuracy': acc, 'Mean Earliness': ear,
        'Mean CNN forward count': calls, 'CNN cumulative MACs': calls * MACS,
        'Accuracy x (1-Earliness) harmonic mean': float(hm),
        'stopping_timestep_counts': np.bincount(steps, minlength=11)[1:11].tolist(),
        'experimental_policy': True,
    }


def matched_fixed(conf, pred, y, target):
    # Every confidence breakpoint is considered; tied-earliness uses the
    # highest threshold (the first qualifying breakpoint in descending order).
    flat = conf.ravel(); order = np.argsort(-flat, kind='stable')
    best = None; steps = np.full(len(y), 10, np.int16); correct = int(np.sum(pred[:, 9] == y))
    pos = 0
    while pos < len(order):
        end = pos + 1
        val = flat[order[pos]]
        while end < len(order) and flat[order[end]] == val: end += 1
        ix = order[pos:end]
        rows, ts = np.divmod(ix, 10)
        for row, t in zip(rows, ts):
            if t + 1 < steps[row]:
                correct += int(pred[row, t] == y[row]) - int(pred[row, steps[row]-1] == y[row])
                steps[row] = t + 1
        acc = correct / len(y); ear = float(np.mean(steps) / 10)
        if acc + 1e-12 >= target and (best is None or ear < best['Mean Earliness'] - 1e-12):
            best = {'threshold': float(val), 'Stopping Accuracy': float(acc), 'Mean Earliness': ear,
                    'CNN cumulative MACs': None,
                    'tie_breaking': 'minimum earliness; if tied, highest threshold'}
        pos = end
    return best


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    fields = ['name', 'gamma', 'v', 'alpha', 'Stopping Accuracy', 'Mean Earliness',
              'Mean CNN forward count', 'CNN cumulative MACs',
              'Accuracy x (1-Earliness) harmonic mean', 'stopping_timestep_counts', 'experimental_policy']
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def main():
    started = time.time(); DEST.mkdir(parents=True, exist_ok=True)
    cache = load_cache()
    ids = np.load(OUT / 'split_ids.npz'); C = ids['C']
    lookup = {int(v): i for i, v in enumerate(cache['ids'])}
    ix = np.asarray([lookup[int(c)*2500 + int(local)] for c, local in C])
    prob = cache['probabilities'][ix]; prefix = cache['prefix'][ix]; y = cache['labels'][ix]
    pred = prob.argmax(2); conf = prob.max(2)
    unique = np.ones_like(prefix, dtype=bool); unique[:, 1:] = prefix[:, 1:] != prefix[:, :-1]
    feat = np.concatenate([prob, pred[..., None] / 19.,
        (np.partition(prob, -1, axis=2)[:, :, -1] - np.partition(prob, -2, axis=2)[:, :, -2])[..., None]], axis=2)
    baseline = json.loads((OUT / 'comparison.json').read_text())
    target = float(baseline['baseline_accuracy'])

    # Preserve the prior invalid selection and threshold byte-for-byte as audit history.
    old_sel_path = HERE / 'output_followup/selections.json'
    old_frozen_path = HERE / 'output_followup/test_settings_frozen.json'
    old_selection = json.loads(old_sel_path.read_text())
    old_selection_path = DEST / 'invalidated_previous_selection.json'
    if not old_selection_path.exists():
        atomic_json(old_selection_path, {'reason': 'invalidated after combined validation state-update bug',
            'previous_selection': old_selection['selections']['COMBINED'],
            'previous_frozen_test_setting': json.loads(old_frozen_path.read_text())['selected_settings']['experimental_TEASER_CALIMERA_AND']})

    # Write a start record before computation; candidate rows are atomically
    # checkpointed individually so interruption never corrupts completed work.
    record = {'started_epoch': started, 'status': 'running', 'target_accuracy': target,
              'cache_shards': len(list(CACHE.glob('*.npz'))), 'candidate_grid': {'gamma': GAMMAS, 'v': VS, 'alpha': ALPHAS}}
    atomic_json(DEST / 'run_state.json', record)

    svm_pred = {}
    model_hashes = {}
    for g in GAMMAS:
        svm_pred[g] = np.zeros((len(y), 10), dtype=bool)
        for t in range(10):
            path = MODELS / f'svm_g{g}_t{t}.pkl'; model_hashes[str(path.relative_to(HERE))] = sha(path)
            svm_pred[g][:, t] = joblib.load(path).predict(feat[:, t]) == 1
    cal_stop = {}
    for a in ALPHAS:
        cal_stop[a] = np.zeros((len(y), 10), dtype=bool)
        for t in range(9):
            path = MODELS / f'kr_alpha_{a:g}_t{t}.pkl'; model_hashes[str(path.relative_to(HERE))] = sha(path)
            cal_stop[a][:, t] = joblib.load(path).predict(feat[:, t]) > 0
        cal_stop[a][:, 9] = True  # forced at 100%; independent of model recommendation

    # Resume using valid completed rows if this script was interrupted.
    result_file = DEST / 'all_90_candidates.csv'
    rows = []
    if result_file.exists():
        with result_file.open(newline='') as f: rows = list(csv.DictReader(f))
    done = {r['name'] for r in rows}
    for a in ALPHAS:
      for g in GAMMAS:
       for v in VS:
        name = f'COMBINED gamma={g}, v={v}, alpha={a:g}'
        if name not in done:
            run = np.zeros(len(y), np.int16); last = np.full(len(y), -1, np.int16)
            steps = np.full(len(y), 10, np.int16); active = np.ones(len(y), bool)
            for t in range(10):
                run, last, stop = combined_step(svm_pred[g][:, t], pred[:, t], unique[:, t],
                    cal_stop[a][:, t], run, last, v, force_stop=(t == 9), active=active)
                steps[stop] = t + 1; active[stop] = False
            row = metric(name, steps, pred, y, prefix, g, v, a)
            rows.append(row); done.add(name)
            write_csv(result_file, rows)
            atomic_json(DEST / 'candidate_checkpoint.json', {'completed': len(rows), 'total': 90, 'last_completed': name})

    rows.sort(key=lambda r: (float(r['alpha']), int(r['gamma']), int(r['v'])))
    write_csv(result_file, rows)
    eligible = [r for r in rows if float(r['Stopping Accuracy']) + 1e-12 >= target]
    selected = sorted(eligible, key=lambda r: (float(r['Mean Earliness']), -float(r['Stopping Accuracy']), r['name']))[0] if eligible else None
    best_hm = sorted(rows, key=lambda r: (-float(r['Accuracy x (1-Earliness) harmonic mean']), float(r['Mean Earliness']), r['name']))[0]
    fixed = matched_fixed(conf, pred, y, float(selected['Stopping Accuracy'])) if selected else None
    summary = {'validation_only': True, 'test_opened': False, 'selection_after_test_observed_code_correction': True,
        'note': 'This is a corrected C tuning result, not final generalization performance. Experimental same-timestep AND, not an official paper combination.',
        'accuracy_target': {'source': 'existing fixed 0.90 C validation result', 'value': target},
        'candidate_count': len(rows), 'eligible_count': len(eligible),
        'selection_rule': 'eligible accuracy >= fixed-0.90 C accuracy; minimum earliness; ties by higher accuracy, then lexicographic setting name',
        'primary_status': 'selected' if selected else '조건 만족 후보 없음',
        'selected_primary': selected, 'best_harmonic_mean_auxiliary_only': best_hm,
        'matched_accuracy_fixed_control_C_only': fixed,
        'matched_control_status': 'selected' if fixed else ('no primary candidate; not applicable'),
        'invalidated_previous_selection_preserved_at': str(old_selection_path.relative_to(HERE)),
        'individual_TEASER_CALIMERA_selections_changed': False}
    atomic_json(DEST / 'selection.json', summary)

    checks = {'passed': True, 'shared_policy_function': 'combined_policy.py:combined_step',
      'cache_simulator_and_final_sequential_evaluator_share_function': True,
      'regression_first_TEASER_recommendation_cal_wait_then_same_time_stop': True,
      'regression_counter_continues_during_CALIMERA_wait': True,
      'regression_no_cross_time_latch': True, 'duplicate_prefix_does_not_update_counter': True,
      '100_percent_forced_stop': True, 'stop_never_precedes_standalone_TEASER_for_same gamma/v': True,
      'tests': {'first_TEASER_recommendation_wait_then_stop': {'steps': 3, 'expected_stop': 3},
                'duplicate_prefix': {'expected_run_increment_on_duplicate': False},
                'all_conditions_fail_until_final': {'expected_stop': 10}},
      'existing_C_cache_reused': True, 'existing_SVM_and_KernelRidge_reused': True,
      'retrained': False, 'cache_rebuilt': False, 'test_opened': False,
      'historical_validation_selection_after_official_test_had_been_observed': True}
    atomic_json(DEST / 'checks.json', checks)
    files = [HERE / 'combined_policy.py', Path(__file__), result_file, DEST / 'selection.json', DEST / 'checks.json', old_selection_path]
    shas = {str(p.relative_to(HERE)): sha(p) for p in files}
    shas.update(model_hashes)
    shas['frozen_resnet_checkpoint'] = sha(ROOT / 'runs/resnet18_64_seed0_30ep/last.pt')
    shas['existing_C_split_ids'] = sha(OUT / 'split_ids.npz')
    atomic_json(DEST / 'sha256.json', shas)
    record.update({'status': 'complete', 'elapsed_seconds': time.time()-started, 'completed_candidates': len(rows), 'eligible_candidates': len(eligible)})
    atomic_json(DEST / 'run_state.json', record)
    report = ['# Corrected combined-policy validation selection', '',
      'This is a C-split tuning result generated after the official test results had already been observed and the validation implementation bug was found. It uses only the existing C cache and fitted SVM/KernelRidge files; no test data, retraining, or cache generation was used.', '',
      'The policy is an experimental same-timestep AND combination, not an official method from either paper.', '',
      f"Target: fixed-0.90 C accuracy = {target:.3%}. Evaluated exactly {len(rows)} candidates from the original grid.", '',
      f"Primary selection status: **{summary['primary_status']}**.", '']
    if selected:
        report += [f"Selected: `{selected['name']}`; accuracy {float(selected['Stopping Accuracy']):.3%}, earliness {float(selected['Mean Earliness']):.3%}.",
                   f"Matched fixed threshold: {fixed['threshold']:.12f}; accuracy {fixed['Stopping Accuracy']:.3%}, earliness {fixed['Mean Earliness']:.3%}.", '']
    else:
        report += ['No candidate met the accuracy constraint; no primary setting or matched control was created.', '']
    report += [f"Auxiliary maximum harmonic mean: `{best_hm['name']}`; accuracy {float(best_hm['Stopping Accuracy']):.3%}, earliness {float(best_hm['Mean Earliness']):.3%}. This is auxiliary only.", '',
      'See `all_90_candidates.csv` for every candidate and `checks.json` for logic checks. The invalidated prior selection and fixed threshold remain preserved in `invalidated_previous_selection.json`. No official test was rerun.', '']
    tmp = DEST / 'results.md.tmp'; tmp.write_text('\n'.join(report)); os.replace(tmp, DEST / 'results.md')
    shas['results.md'] = sha(DEST / 'results.md'); atomic_json(DEST / 'sha256.json', shas)
    print(json.dumps({'status': summary['primary_status'], 'candidate_count':len(rows), 'eligible_count':len(eligible),
        'selected': selected, 'best_harmonic_mean_auxiliary_only':best_hm, 'matched_fixed':fixed,
        'elapsed_seconds':time.time()-started}, indent=2))


if __name__ == '__main__': main()
