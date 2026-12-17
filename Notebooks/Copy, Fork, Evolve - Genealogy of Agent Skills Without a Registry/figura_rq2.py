import argparse
import json
import math
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


CUE_LABELS = {
    'filesystem': 'Filesystem',
    'shell': 'Shell execution',
    'network': 'Network',
    'credentials': 'Credentials',
    'package_install': 'Package install',
}


def plot_sensitive_cues(pilot):
    examined = pilot['examined']
    groups = (
        ('counts_by_cue', 'Broad screen', '#17375b', -0.175),
        ('code_context_by_cue', 'Code-context subset', '#13645d', 0.175),
    )
    ink = '#233243'
    positions = range(len(CUE_LABELS))
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']}):
        fig = plt.figure(figsize=(10.2, 1060 / 150), dpi=150, facecolor='white')
        ax = fig.add_axes((0.294, 0.203, 0.648, 0.604))
        fig.text(0.5, 0.985, f'Introduced cues in {examined:,} changes',
                 ha='center', va='top', fontsize=27, weight='bold', color=groups[0][2])

        for field, label, color, offset in groups:
            counts = [pilot[field][name] for name in CUE_LABELS]
            bars = ax.barh([index + offset for index in positions],
                           [100 * count / examined for count in counts],
                           height=0.28, color=color, label=label)
            ax.bar_label(bars, labels=[str(count) for count in counts], padding=5,
                         fontsize=22, color=color)

        peak = 100 * max(pilot['counts_by_cue'].values()) / examined
        right = max(0.5, math.ceil((peak + 0.12) * 2) / 2)
        ax.set(xlim=(0, right), ylim=(4.73, -0.47), yticks=list(positions),
               yticklabels=list(CUE_LABELS.values()))
        ax.set_xlabel('Share of examined changes (%)', fontsize=24, color=ink, labelpad=7)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.tick_params(axis='x', length=0, pad=7, labelsize=23, colors=ink)
        ax.tick_params(axis='y', length=0, pad=12, labelsize=23, colors=ink)
        ax.spines[['right', 'top']].set_visible(False)
        for name in ('left', 'bottom'):
            ax.spines[name].set_color(ink)
            ax.spines[name].set_linewidth(1.4)
        ax.grid(axis='x', color='#d9e0e7', linewidth=0.9)
        ax.set_axisbelow(True)
        ax.legend(loc='upper left', bbox_to_anchor=(-0.003, 1.186), ncol=2, borderaxespad=0,
                  borderpad=0, frameon=False, handlelength=1, handletextpad=0.3,
                  columnspacing=1.12, fontsize=23, labelcolor=ink)
    return fig


def main():
    parser = argparse.ArgumentParser(description='Render Figure 3 from a recorded RQ2 run.')
    parser.add_argument('results', type=Path, help='Path to the RQ2 results JSON.')
    parser.add_argument('output', type=Path, help='Destination image path.')
    args = parser.parse_args()
    pilot = json.loads(args.results.read_text(encoding='utf-8'))['O6']
    figure = plot_sensitive_cues(pilot)
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == '__main__':
    main()
