"""From measured pulses and model checkpoints to Tables S3鈥揝6."""
import csv
import json
from pathlib import Path

import numpy as np

from . import core

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('RPS', 'HAR')
MODELS = ('SLP', 'without_reservoir', 'RC')
PULSES = ('stimulus', 'read', 'positive', 'negative')
PITCH_MM = 0.050
LAYERS = 8


def save(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.15g') if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def integrate(folder):
    """S13. Voltage in V, recorded current in nA and time in ms yield pJ."""
    records, traces = [], {}
    for name in PULSES:
        raw = ROOT / 'data/pulses' / (name + '.csv')
        t, v, i = np.loadtxt(raw, delimiter=',', skiprows=1).T
        zero = np.abs(v) < 0.01 * np.abs(v).max()
        if not (zero.any() and np.all(np.diff(t) > 0) and np.isfinite([t, v, i]).all()):
            raise ValueError(f'Invalid trace: {name}')
        baseline = np.median(i[zero])
        current = baseline - i
        power = np.abs(v * current)
        energy = np.r_[0., np.cumsum(np.diff(t) * (power[:-1] + power[1:]) / 2)]
        np.testing.assert_allclose(energy[-1], np.trapezoid(power, t))
        records.append(dict(pulse=name, baseline_nA=baseline, integrated_pJ=energy[-1],
                            used_pJ=round(float(energy[-1]), 2)))
        traces[name] = np.column_stack([t, v, current, power, energy])
        with (folder / f'S33_{name}.csv').open('w', newline='') as f:
            np.savetxt(f, traces[name], delimiter=',', fmt='%.15g',
                       header='time_ms,voltage_V,current_nA,power_nW,energy_pJ', comments='')
    save(folder / 'pulse_energies.csv', records)
    return {x['pulse']: x['used_pJ'] for x in records}, traces


def stimulus_counts(models):
    """Count logical ones on the official test partitions before any pooling."""
    data = ROOT / 'data/prepared'
    images = np.load(data / 'aligned_aug_36x24.npy', mmap_mode='r')
    with np.load(data / 'LABELS.npz') as labels:
        rps = core.rwords(images[0:1, ~labels['training']])[0]
    with np.load(models / 'HAR_RC_20261102.npz') as model:
        q = model['thresholds']
    with np.load(data / 'har_heldout_test.npz') as test:
        har = core.hwords(test['x'], q)
    ones = np.array([i.bit_count() for i in range(16)])
    # Both HAR intervals use the same set of words (200 and 300 ms).
    return {task: (words[0].size * branches, ones[words].sum() * branches / len(words))
            for task, words, branches in [('RPS', rps, 1), ('HAR', har, 2)]}


def programming(name, seed, pulse, models):
    """One write from Gmin. Candidate 63 already equals the initial state."""
    with np.load(models / f'{name}_{seed}.npz') as model:
        indices = np.stack([model['positive_indices'], model['negative_indices']])
        _, pos, neg, *_ = core.mapping(model['weights'], core.LEVELS)
        np.testing.assert_array_equal(indices, np.stack([pos, neg]))
    steps = indices.astype(int) + 1
    steps[indices == core.LEVELS.argmin()] = 0
    positive = int(np.minimum(steps, 32).sum())
    negative = int(np.maximum(steps - 32, 0).sum())
    up = positive * pulse['positive'] / 1e6
    down = negative * pulse['negative'] / 1e6
    return dict(model=name, seed=seed, weights=indices[0].size, positive_count=positive,
                negative_count=negative, positive_uJ=up, negative_uJ=down, total_uJ=up + down)


def summarize(results_path, folder, pulse):
    results = json.loads(results_path.read_text(encoding='utf-8'))
    models = results_path.parent / 'models'
    if not models.is_dir():
        models = ROOT / 'models'
    counts = stimulus_counts(models)
    reference = json.loads((ROOT / 'reference/resources.json').read_text())
    metrics, inference, writes, seeds, matrices = {}, {}, {}, [], {}
    for task in TASKS:
        for model in MODELS:
            name = task + '_' + model
            base = results[name]['without_variability']['per_seed']
            with np.load(results_path.parent / f'{name}_predictions.npz') as draws:
                scores = (draws['prediction'] == draws['y']).mean(axis=-1) * 100
            if scores.shape != (3, 100) or len(base) != 3:
                raise ValueError(f'Expected three seeds and 100 draws each for {name}')
            accuracy = np.array([s['accuracy'] for s in base])
            cm = np.array([s['confusion'] for s in base])
            if model == 'RC':
                matrices[task] = (cm / cm.sum(-1, keepdims=True)).mean(0) * 100
                with (folder / f'S32_{task}.csv').open('w', newline='') as f:
                    np.savetxt(f, matrices[task], delimiter=',', fmt='%.12g')
            per_seed = [programming(name, row['seed'], pulse, models) for row in base]
            seeds.extend(per_seed)
            weights = per_seed[0]['weights']
            nvm = weights * 2
            pr, stimuli = counts[task] if model == 'RC' else (0, 0)
            resources = dict(features=weights // cm.shape[-1], PR=pr, NVM=nvm, total=pr+nvm)
            if resources != reference[name]:
                raise ValueError(f'Cell count mismatch: {name}')
            metrics[name] = dict(model=name, **resources, weights=weights,
                                 without_variability_mean=accuracy.mean(), training_seed_sd=accuracy.std(ddof=1),
                                 with_variability_mean=scores.mean(), with_variability_sd=scores.std(ddof=1))
            # S14鈥揝15. One final read per PR and one read per active NVM.
            stim, pr_read, nvm_read = np.array([stimuli * pulse['stimulus'],
                                               pr * pulse['read'], nvm * pulse['read']]) / 1e6
            total = stim + pr_read + nvm_read
            inference[name] = dict(model=name, mean_stimuli=stimuli, stimulus_uJ=stim, PR_read_uJ=pr_read,
                                   NVM_read_uJ=nvm_read, total_uJ=total)
            energies = [row['total_uJ'] for row in per_seed]
            writes[name] = dict(model=name, weights=weights,
                                positive_uJ=np.mean([row['positive_uJ'] for row in per_seed]),
                                negative_uJ=np.mean([row['negative_uJ'] for row in per_seed]),
                                total_uJ=np.mean(energies), sd_uJ=np.std(energies, ddof=1))
            for table in (inference, writes):
                table[name]['change_vs_SLP_pct'] = 100 * (table[name]['total_uJ'] /
                                                         table[task + '_SLP']['total_uJ'] - 1)
    save(folder / 'S3_accuracy.csv', list(metrics.values()))
    save(folder / 'S4_inference.csv', list(inference.values()))
    save(folder / 'S5_programming.csv', list(writes.values()))
    save(folder / 'programming_by_seed.csv', seeds)
    return metrics, inference, writes, matrices


def architecture(metrics, inference):
    """S16鈥揝19. The same hardware runs RPS and HAR sequentially."""
    def peak(kind, field):
        return max(metrics[t + '_' + kind][field] for t in TASKS)

    capacities = dict(SLP=peak('SLP', 'NVM'), RC=peak('RC', 'PR') + peak('RC', 'NVM'),
                      RRC=peak('RC', 'total'))
    rows, baseline = [], {}
    for label in ('2D SLP', '2D RC', '2D RRC', '3D RC', '3D RRC'):
        dimension, kind = label.split()
        layers = LAYERS if dimension == '3D' else 1
        if capacities[kind] % layers:
            raise ValueError(f'{label}: unequal layer populations')
        sites = capacities[kind] // layers
        area = sites * PITCH_MM**2
        for task in TASKS:
            name = task + ('_SLP' if kind == 'SLP' else '_RC')
            # Table S6 uses Table S3 accuracy in percent at two decimal places.
            accuracy = round(float(metrics[name]['without_variability_mean']), 2)
            product = area * inference[name]['total_uJ']
            efficiency = 1000 * (accuracy / 100) / product
            if kind == 'SLP':
                baseline[task] = efficiency
            rows.append(dict(layout=label, task=task, cells=capacities[kind], layers=layers,
                             sites=sites, area_mm2=area, area_vs_2D_RC_pct=100*sites/capacities['RC'],
                             accuracy_pct=accuracy, EA_uJ_mm2=product, eta_1e3_per_J_mm2=efficiency,
                             gain_vs_2D_SLP=efficiency / baseline[task]))
    return rows
