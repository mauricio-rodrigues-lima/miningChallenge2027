import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from inputs import read_json


def proximity_chart(history):
    scope = history['scopes']['core']
    ink = '#223949'
    groups = [
        ('month', 'Repository-month', '#224c74', 0.13),
        ('whole', 'Whole calendar', '#087d80', -0.13),
    ]
    y = np.arange(2, -1, -1)
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']}):
        fig = plt.figure(figsize=(10.0, 6.375), dpi=160, facecolor='white')
        ax = fig.add_axes((0.33, 0.22, 0.63, 0.61))
        fig.text(0.037, 0.969, 'Timing association after activity conditioning',
                 va='top', fontsize=23, weight='bold', color=ink)
        fig.text(0.037, 0.907, f"Core SKILL.md and Markdown specs ({scope['paired']:,} paired repositories)",
                 va='top', fontsize=17, color=ink)
        for position, window, observed in zip(y, history['windows_days'], scope['observed']):
            y_fig = 0.22 + ((position + 0.45) / 2.90) * 0.61
            fig.text(0.040, y_fig + 0.035, f'{window}-day window', va='center',
                     fontsize=19, weight='bold', color=ink)
            fig.text(0.040, y_fig - 0.022, f'Observed {100 * observed:.1f}%',
                     va='center', fontsize=18, color=ink)
        handles, ends = [], [0.0]
        for name, label, color, offset in groups:
            summary = scope['baselines'][name]
            mean = 100 * np.array(summary['difference'])
            intervals = 100 * np.array(summary['ci_95'])
            ends.extend(intervals.ravel())
            ax.errorbar(mean, y + offset, xerr=[mean - intervals[:, 0], intervals[:, 1] - mean],
                        fmt='o', color=color, markersize=9, capsize=5, capthick=1.9, elinewidth=2.8)
            handles.append(Line2D([0], [0], color=color, lw=2.8, marker='o', markersize=9, label=label))
        pad = max(0.08, (max(ends) - min(ends)) * 0.10)
        ax.set(xlim=(min(ends) - pad, max(ends) + pad), ylim=(-0.45, 2.45), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:+g}' if value else '0'))
        ax.tick_params(axis='x', length=0, pad=9, labelsize=17, colors=ink)
        ax.set_xlabel('Observed minus baseline (percentage points)', color=ink, fontsize=18, labelpad=9)
        ax.axvline(0, color='#8394a8', linewidth=1.6)
        ax.grid(axis='x', color='#dbe1e7')
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.014),
                   ncol=2, frameon=False, fontsize=17, labelcolor=ink, columnspacing=5)
    return fig


def main():
    parser = argparse.ArgumentParser(description='Render the activity-conditioned proximity figure.')
    parser.add_argument('history', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    figure = proximity_chart(read_json(args.history))
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == '__main__':
    main()
