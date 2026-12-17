import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from histories import BROAD_SKILL, BROAD_SPEC, CORE_SKILL, CORE_SPEC
from inputs import read_json


SEED = 2027
DAY = 86_400
WINDOWS = np.array([7, 30, 90])
SECONDS = WINDOWS * DAY
ASSIGNMENTS = 199
BOOTSTRAPS = 1999


def rng_for(*labels):
    payload = '|'.join(map(str, (SEED, *labels))).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big'))


def nearest(anchors, targets):
    right = np.searchsorted(targets, anchors)
    next_date = targets[np.minimum(right, len(targets) - 1)]
    last_date = targets[np.maximum(right - 1, 0)]
    return np.minimum(np.abs(next_date - anchors), np.abs(last_date - anchors))


def forward(anchors, targets, calendar_end):
    eligible = anchors[anchors <= calendar_end - 30 * DAY]
    right = np.searchsorted(targets, eligible, side='right')
    next_date = targets[np.minimum(right, len(targets) - 1)]
    hits = (right < len(targets)) & (next_date - eligible <= 30 * DAY)
    return len(eligible), int(hits.sum())


def label_dates(calendar, spec_mask, rng, *, by_month):
    if by_month:
        months = calendar.astype('datetime64[s]').astype('datetime64[M]')
        boundaries = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(calendar)]
    else:
        boundaries = np.array([0, len(calendar)])

    assignments = np.empty((ASSIGNMENTS, int(spec_mask.sum())), dtype=np.int64)
    cursor = 0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        label_count = int(spec_mask[start:end].sum())
        if not label_count:
            continue
        universe = int(end - start)
        target = assignments[:, cursor:cursor + label_count]
        if label_count == universe:
            target[:] = calendar[start:end]
        elif label_count == 1:
            target[:, 0] = calendar[rng.integers(start, end, size=ASSIGNMENTS)]
        else:
            for row in target:
                indices = rng.choice(universe, size=label_count, replace=False, shuffle=False)
                row[:] = calendar[start + np.sort(indices)]
        cursor += label_count
    assert cursor == assignments.shape[1]
    return assignments


def shares(anchors, targets):
    gaps = nearest(anchors, targets)
    return (gaps[:, None] <= SECONDS).mean(axis=0)


def analyze_repo(repository, calendar, flags, skill_bit, spec_bit, scope):
    skill_mask, spec_mask = (flags & skill_bit) != 0, (flags & spec_bit) != 0
    if not skill_mask.any() or not spec_mask.any():
        return None
    skill, spec = calendar[skill_mask], calendar[spec_mask]
    gap = nearest(skill, spec)
    observed = (gap[:, None] <= SECONDS).mean(axis=0)
    order = 'skill_first' if skill[0] < spec[0] else 'spec_first' if skill[0] > spec[0] else 'tied'
    null = {}
    for mode in ('month', 'whole'):
        dates = label_dates(calendar, spec_mask, rng_for(repository, scope, mode), by_month=mode == 'month')
        null[mode] = np.array([shares(skill, randomized) for randomized in dates])
    return dict(
        order=order, skills=len(skill), specs=len(spec), commits=len(calendar),
        same_commit=float((skill_mask & spec_mask).sum() / len(skill)),
        gap_days=float(np.median(gap) / DAY), observed=observed, null=null,
        skill_to_spec=forward(skill, spec, calendar[-1]),
        spec_to_skill=forward(spec, skill, calendar[-1]),
    )


def bootstrap(differences, scope, mode):
    rng = rng_for('bootstrap', scope, mode)
    n = len(differences)
    sampled = np.empty((BOOTSTRAPS, len(WINDOWS)))
    for start in range(0, BOOTSTRAPS, 60):
        chunk = sampled[start:start + 60]
        chunk[:] = differences[rng.integers(0, n, size=(len(chunk), n))].mean(axis=1)
    return np.quantile(sampled, [0.025, 0.975], axis=0).T.tolist()


def aggregate(repositories, scope):
    observed = np.array([item['observed'] for item in repositories])
    result = {
        'paired': len(repositories),
        'order': {key: sum(item['order'] == key for item in repositories)
                  for key in ('skill_first', 'spec_first', 'tied')},
        'skill_commits': sum(item['skills'] for item in repositories),
        'spec_commits': sum(item['specs'] for item in repositories),
        'calendar_commits': sum(item['commits'] for item in repositories),
        'median_of_repo_medians_days': float(np.median([item['gap_days'] for item in repositories])),
        'repositories_with_same_commit': sum(item['same_commit'] > 0 for item in repositories),
        'repository_mean_same_commit': float(np.mean([item['same_commit'] for item in repositories])),
        'observed': observed.mean(axis=0).tolist(),
        'baselines': {},
    }
    for key in ('skill_to_spec', 'spec_to_skill'):
        eligible = [(n, hits) for item in repositories for n, hits in [item[key]] if n]
        result[key] = dict(repositories=len(eligible), anchors=sum(n for n, _ in eligible),
                           share=float(np.mean([hits / n for n, hits in eligible])))
    for mode in ('month', 'whole'):
        null = np.array([item['null'][mode] for item in repositories])
        expected = null.mean(axis=1)
        difference = observed - expected
        draw_means = null.mean(axis=0)
        p = (1 + np.sum(draw_means >= observed.mean(axis=0) - 1e-12, axis=0)) / (ASSIGNMENTS + 1)
        result['baselines'][mode] = dict(
            expected=expected.mean(axis=0).tolist(), difference=difference.mean(axis=0).tolist(),
            ci_95=bootstrap(difference, scope, mode), excess_p=p.tolist(),
        )
    return result


def run(archive, snapshot, output):
    cutoff_utc = read_json(snapshot)['collection_end_utc']
    cutoff_ts = datetime.fromisoformat(cutoff_utc).timestamp()
    scope_bits = {
        'core': (CORE_SKILL, CORE_SPEC), 'broader': (BROAD_SKILL, BROAD_SPEC),
        'core_july': (CORE_SKILL, CORE_SPEC), 'broader_july': (BROAD_SKILL, BROAD_SPEC),
    }
    groups = {key: [] for key in scope_bits}
    with np.load(archive, allow_pickle=False) as data:
        repos, offsets, calendar, flags = (data[key] for key in ('repositories', 'offsets', 'times', 'flags'))
        result = dict(
            sample_size=len(repos), workers=int(data['workers']), git=str(data['git']),
            cutoff_utc=cutoff_utc, windows_days=WINDOWS.tolist(),
            assignments=ASSIGNMENTS, bootstraps=BOOTSTRAPS, seed=SEED,
        )
    for i, repository in enumerate(repos):
        start, end = offsets[i:i + 2]
        if start != end:
            index = np.argsort(calendar[start:end], kind='stable')
            times, masks = calendar[start:end][index], flags[start:end][index]
            through_july = np.searchsorted(times, cutoff_ts, side='right')
            for scope, (skill_bit, spec_bit) in scope_bits.items():
                stop = through_july if scope.endswith('_july') else len(times)
                metrics = analyze_repo(repository, times[:stop], masks[:stop], skill_bit, spec_bit, scope)
                if metrics is not None:
                    groups[scope].append(metrics)
        if (i + 1) % 250 == 0:
            print(f'Repository baselines: {i + 1:,}/{len(repos):,}', flush=True)
    result['scopes'] = {scope: aggregate(items, scope) for scope, items in groups.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(output)
    print(output, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Calculate observed and activity-conditioned proximity.')
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.archive, args.snapshot, args.output)


if __name__ == '__main__':
    main()
