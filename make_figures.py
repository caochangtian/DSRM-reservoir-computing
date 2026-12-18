"""Generate the numerical panels of Fig. 5 and Figs. S32–S36 as SVG."""
import argparse
from html import escape
from pathlib import Path

import numpy as np

from src.analysis import (ROOT, TASKS, MODELS, integrate, summarize, architecture, save)

BLUE, LIGHT, RED, PINK = '#4189B5', '#B2D0E1', '#DE7B75', '#F2B3AE'
INK, GRID = '#203347', '#DDE5EB'


def text(x, y, label, size=15, anchor='middle', color=INK, bold=False):
    weight = 700 if bold else 400
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(label))}</text>')


def rect(x, y, width, height, color):
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
            f'height="{height:.2f}" fill="{color}"/>')


def line(x1, y1, x2, y2, color=GRID, width=1):
    return (f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def export(path, parts, width=680, height=421):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" font-family="Arial, sans-serif">')
    path.write_text('\n'.join([svg, rect(0, 0, width, height, 'white'), *parts, '</svg>']),
                    encoding='utf-8', newline='\n')


def bars(path, title, labels, series, ymax, fmt, errors=None, stacked=False):
    """One group for each task or layout. Errors are sample standard deviations."""
    parts = [text(22, 30, title, 20, 'start', bold=True)]
    legend_width = sum(44 + len(name)*8 for name, _, _ in series if name)
    x = (680 - legend_width) / 2
    for name, color, _ in series:
        if name:
            parts += [rect(x, 53, 16, 12, color), text(x+22, 65, name, 14, 'start')]
            x += 44 + len(name)*8
    scale = 270 / ymax
    for v in np.linspace(0, ymax, 6):
        y = 362 - v*scale
        parts += [line(74, y, 660, y), text(63, y+5, f'{v:,.3g}' if v < 1000 else f'{v:,.0f}', 14, 'end')]
    step = 586 / len(labels)
    count = 1 if stacked else len(series)
    width = min(68, step * .73 / count)
    for j, label in enumerate(labels):
        center = 74 + step*(j+.5)
        parts.append(text(center, 392, label, 15, bold=True))
        total = 0
        for k, (_, color, values) in enumerate(series):
            x = center if stacked else center + (k-(count-1)/2)*width
            value = values[j]
            total = total + value if stacked else value
            y = 362 - total*scale
            parts.append(rect(x-width*.45, y, width*.90, value*scale, color[j] if isinstance(color, list) else color))
            if errors is not None:
                e = errors[k][j] * scale
                parts.append(line(x, y-e, x, y+e, INK, 1.6))
                for yy in (y-e, y+e):
                    parts.append(line(x-6, yy, x+6, yy, INK, 1.6))
                y -= e
            if not stacked or k == len(series)-1:
                parts.append(text(x, y-9, format(total, fmt), 14, bold=True))
    parts.append(line(74, 362, 660, 362, INK))
    export(path, parts)


def confusion(path, task, matrix):
    labels = (['Rock', 'Paper', 'Scissors'] if task == 'RPS'
              else ['Walk', 'Up', 'Down', 'Sit', 'Stand', 'Lie'])
    parts = [text(22, 30, f'{task} · RC confusion matrix (%)', 20, 'start', bold=True),
             text(24, 71, 'True', 14, 'start'), text(290, 469, 'Predicted class', 15)]
    cell = 354 / len(labels)
    for j, label in enumerate(labels):
        mid = (j + .5)*cell
        parts += [text(113+mid, 68, label, 14), text(103, 87+mid, label, 14, 'end')]
        for k, value in enumerate(matrix[j]):
            x, y = 113+cell*k, 82+cell*j
            rgb = [round(248-(248-c)*value/100) for c in (40, 105, 156)]
            parts += [rect(x, y, cell-1, cell-1, 'rgb(%d,%d,%d)' % tuple(rgb)),
                      text(x+cell/2, y+cell/2+5, f'{value:.1f}', 14, color='white' if value > 62 else INK)]
    export(path, parts, 490, 495)


def waveforms(path, traces):
    specs = ['Stimulus · +2 V, 5 ms', 'Read · +1 V, 100 ms', 'Write · +3 V, 1 ms', 'Write · −3 V, 1 ms']
    quantities = ['Voltage (V)', 'Corrected current (nA)', 'Power (nW)', 'Energy (pJ)']
    parts = []
    for col, (title, data) in enumerate(zip(specs, traces.values())):
        x = 75 + 296*col
        t = data[:, 0]
        parts.append(text(x+105, 30, title, 17, bold=True))
        for row, label in enumerate(quantities):
            y = 78 + row*163
            v = data[:, row+1]
            lo, hi = min(0, v.min()), max(0, v.max())
            parts.append(text(x, y-12, label, 14, 'start', bold=True))
            for val in np.linspace(lo, hi, 3):
                yy = y + 108 * (hi-val)/(hi-lo)
                parts += [line(x, yy, x+205, yy), text(x-7, yy+4, f'{val:.2f}' if row == 3 else f'{val:.3g}', 12, 'end')]
            points = ' '.join(f'{a:.2f},{b:.2f}' for a, b in zip(
                x+205*(t-t[0])/np.ptp(t), y+108*(hi-v)/(hi-lo)))
            color = [BLUE, BLUE, RED, INK][row]
            parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
            for tx in np.linspace(t[0], t[-1], 3):
                parts.append(text(x+205*(tx-t[0])/np.ptp(t), y+125, f'{tx:.3g}', 12))
        parts.append(text(x+103, 722, 'Time (ms)', 15))
    export(path, parts, 1200, 750)


def generate(results_path, output):
    output.mkdir(exist_ok=True, parents=True)
    pulse, traces = integrate(output)
    metrics, inference, writes, matrices = summarize(results_path, output, pulse)
    layouts = architecture(metrics, inference)
    save(output / 'S6_architectures.csv', layouts)
    save(output / 'metrics.csv', list(metrics.values()))
    allocations = []
    for row in layouts:
        label, task = row['layout'], row['task']
        kind = 'SLP' if label.endswith('SLP') else 'RC'
        active = metrics[task + '_' + kind]
        allocations.append(dict(layout=label, task=task, active_PR=active['PR'],
                                active_NVM=active['NVM'], unused=row['cells'] - active['total'],
                                capacity=row['cells']))
    save(output / 'S35_allocation.csv', allocations)
    waveforms(output / 'S33_pulses.svg', traces)
    for task in TASKS:
        confusion(output / f'{task}_confusion.svg', task, matrices[task])
        labels = ['SLP', 'Without reservoir', 'With reservoir']
        rows = [metrics[task + '_' + model] for model in MODELS]

        def values(field):
            return [row[field] for row in rows]

        bars(output / f'{task}_accuracy.svg', f'{task} · Classification accuracy (%)', labels,
             [('Without variability', LIGHT, values('without_variability_mean')),
              ('With variability', BLUE, values('with_variability_mean'))], 110, '.2f',
             [values('training_seed_sd'), values('with_variability_sd')])
        bars(output / f'{task}_devices.svg', f'{task} · Active cells', labels,
             [('NVM', BLUE, values('NVM')), ('PR', RED, values('PR'))],
             6000 if task == 'RPS' else 10000, ',.0f', stacked=True)

    for filename, title, values_by_model, ymax, fmt in [
            ('5f_inference', 'Inference energy (μJ per sample)', inference, 5, '.3f'),
            ('5g_programming', 'Weight programming energy (μJ)', writes, 30, '.2f')]:
        series = [(model, color, [values_by_model[t+'_'+model]['total_uJ'] for t in TASKS])
                  for model, color in [('SLP', BLUE), ('RC', RED)]]
        bars(output / f'{filename}.svg', title, TASKS, series, ymax, fmt)

    area = [x for x in layouts if x['task'] == 'RPS' and x['layout'] != '2D SLP']
    bars(output / '5h_area.svg', 'Projected area relative to 2D RC (%)',
         [x['layout'] for x in area], [('', [BLUE, LIGHT, PINK, RED],
                                       [x['area_vs_2D_RC_pct'] for x in area])], 120, '.2f')
    series = [(label, color, [x['eta_1e3_per_J_mm2'] for x in layouts if x['layout'] == label])
              for label, color in [('2D SLP', BLUE), ('2D RC', LIGHT), ('3D RRC', RED)]]
    bars(output / '5i_efficiency.svg', 'Accuracy-weighted energy–area efficiency (10³ J⁻¹ mm⁻²)',
         TASKS, series, 750, '.1f')
    bars(output / 'S36_product.svg', 'Energy–area product (μJ mm²)', [x['layout'] for x in layouts[::2]],
         [(task, color, [x['EA_uJ_mm2'] for x in layouts if x['task'] == task])
          for task, color in zip(TASKS, [BLUE, RED])], 110, '.2f')
    print('Tables S3–S6 and SVG panels:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'verification/checkpoints/results.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/figures')
    args = parser.parse_args()
    generate(args.results, args.output)
