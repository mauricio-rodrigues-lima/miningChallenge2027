import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from histories import Components, DAY


SEED = 20261016
HORIZONS = (30, 90, 180)
CONTEXT = ['log_words', 'log_activity', 'log_age']
STRUCTURE = ['headings', 'fences', 'links', 'todo']
EMPTY = {'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391',
         '473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813'}


def load_lineages(path):
    frame = pd.read_json(path, lines=True, compression='gzip', convert_dates=False)
    features = pd.json_normalize([row if isinstance(row, dict) else {} for row in frame['text']])
    return pd.concat([frame.drop(columns=['text']), features], axis=1)


def component_labels(frame):
    links = Components()
    first = {}
    measured = frame.loc[frame['characters'].gt(0) & ~frame['sha'].isin(EMPTY), ['repo', 'sha']]
    for repository, sha in measured.itertuples(index=False, name=None):
        other = first.setdefault(sha, repository)
        links.join(repository, other)
    return frame['repo'].map(links.find)


def eligible(frame, days):
    return frame[frame['addition'] & frame['words'].notna() & frame['follow'].ge(days * DAY)].copy()


def outcome(frame, days):
    return frame['first_edit'].le(days * DAY).to_numpy(dtype=np.int8)


def coverage(frame, days):
    y = outcome(frame, days)
    return dict(eligible=len(frame), edited=int(y.sum()), rate=float(y.mean()),
                repositories=int(frame['repo'].nunique()), components=int(frame['component'].nunique()))


def incidence(frame):
    initial = frame.loc[frame['addition'] & frame['words'].notna(), ['follow', 'first_edit', 'deleted']]
    first = initial['first_edit'].fillna(np.inf).to_numpy()
    deleted = initial['deleted'].fillna(np.inf).to_numpy()
    follow = initial['follow'].to_numpy()
    end = np.minimum(follow, np.minimum(first, deleted))
    status = np.where((first < deleted) & (first <= follow), 1,
                      np.where((deleted <= first) & (deleted <= follow), 2, 0))
    removals = pd.crosstab(end, status).reindex(columns=[0, 1, 2], fill_value=0)
    risk = len(initial) - removals.sum(axis=1).cumsum().shift(fill_value=0)
    hazard = (removals[1] + removals[2]) / risk
    survival_before = (1 - hazard).cumprod().shift(fill_value=1.0)
    edit_incidence = (survival_before * removals[1] / risk).cumsum()
    deleting_incidence = (survival_before * removals[2] / risk).cumsum()
    return {
        'starts': len(initial),
        'horizons': {d: dict(
            edit=float(edit_incidence.loc[edit_incidence.index <= d * DAY].iloc[-1]),
            deletion=float(deleting_incidence.loc[deleting_incidence.index <= d * DAY].iloc[-1]))
            for d in HORIZONS},
    }


def associations(frame):
    rows = []
    for days in HORIZONS:
        cohort = eligible(frame, days)
        y = outcome(cohort, days)
        x = StandardScaler().fit_transform(cohort[CONTEXT + STRUCTURE].to_numpy(dtype=np.float64))
        model = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial())
        regression = model.fit(cov_type='cluster', cov_kwds={'groups': cohort['component'].astype(str)})
        for i, label in enumerate(CONTEXT + STRUCTURE, 1):
            rows.append(dict(days=days, feature=label, odds_ratio=float(np.exp(regression.params[i])),
                             ci=np.exp(regression.conf_int()[i]).tolist(), p=float(regression.pvalues[i])))
    q_values = multipletests([row['p'] for row in rows], method='fdr_bh')[1]
    for row, q in zip(rows, q_values):
        row['q'] = float(q)
    return rows


def split(frame, kind):
    groups = frame['component'].to_numpy()
    if kind == 'grouped':
        splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED)
        train, test = next(splitter.split(groups, groups=groups))
        cutoff = None
    else:
        dates = frame['start'].to_numpy()
        cutoff = float(np.quantile(dates, .70))
        train = np.flatnonzero(dates < cutoff - 90 * DAY)
        test = np.flatnonzero((dates >= cutoff) & ~np.isin(groups, groups[train]))
    assert not set(groups[train]).intersection(groups[test])
    return train, test, cutoff


def score(y, predicted, repo):
    differences = pd.DataFrame({'loss': (y - predicted) ** 2, 'repo': repo})
    return dict(brier=float(brier_score_loss(y, predicted)),
                repository_brier=float(differences.groupby('repo')['loss'].mean().mean()),
                auroc=float(roc_auc_score(y, predicted)),
                average_precision=float(average_precision_score(y, predicted)))


def paired_brier(y, context, structure, components):
    values = (y - structure) ** 2 - (y - context) ** 2
    totals = pd.DataFrame({'loss': values, 'component': components}).groupby('component')['loss'].agg(['sum', 'size'])
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(totals), size=(500, len(totals)))
    draws = totals['sum'].to_numpy()[index].sum(axis=1) / totals['size'].to_numpy()[index].sum(axis=1)
    return {'difference': float(values.mean()), 'interval': np.quantile(draws, [.025, .975]).tolist()}


def predictions(frame, workers):
    y = outcome(frame, 90)
    summaries = {}
    for kind in ('future', 'grouped'):
        train, test, cutoff = split(frame, kind)
        blocks = frame.iloc[test]['component'].to_numpy()
        repo = frame.iloc[test]['repo'].to_numpy()
        stats = dict(train=len(train), test=len(test), test_components=len(set(blocks)), cutoff=cutoff)
        summaries[kind] = stats
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            stats['problem'] = 'Single-outcome or empty split'
            continue
        prevalence = float(y[train].mean())
        stats['test_prevalence'] = float(y[test].mean())
        stats['training_prevalence'] = prevalence
        stats['prevalence_baseline'] = score(y[test], np.full(len(test), prevalence), repo)
        for model in ('logistic', 'forest'):
            tested = {}
            stats[model] = tested
            probs = []
            for name, fields in [('context', CONTEXT), ('structure', CONTEXT + STRUCTURE)]:
                algorithm = (
                    LogisticRegression(max_iter=400, random_state=SEED) if model == 'logistic'
                    else RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=10,
                                                random_state=SEED, n_jobs=workers)
                )
                pipeline = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), algorithm)
                x = frame[fields].to_numpy(dtype=float)
                pipeline.fit(x[train], y[train])
                predicted = pipeline.predict_proba(x[test])[:, 1]
                probs.append(predicted)
                tested[name] = score(y[test], predicted, repo)
            tested.update(paired_brier(y[test], *probs, blocks))
    return summaries


def run(histories, output, workers):
    frame = load_lineages(histories)
    frame['component'] = component_labels(frame)
    frame['log_words'] = np.log1p(frame['words'])
    frame['log_activity'] = np.log1p(frame['activity'])
    frame['log_age'] = np.log1p(frame['age'])
    frame['todo'] = frame['todo'].fillna(False).astype(float)
    core = frame[frame['core']]
    core90 = eligible(core, 90)
    unique = core90.sort_values(['start', 'repo', 'path', 'sha']).drop_duplicates('sha')
    largest = core90['component'].value_counts().index[0]
    outside = core90.loc[core90['component'] != largest]
    result = {
        'software': {'Python': platform.python_version(),
                     'git': subprocess.check_output(['git', '--version'], text=True).strip(),
                     **{key: version(key) for key in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'statsmodels', 'PyYAML')}},
        'lineages': dict(core=len(core), broader=len(frame), core_repositories=core['repo'].nunique(),
                         broader_repositories=frame['repo'].nunique()),
        'coverage': {
            'core': {d: coverage(eligible(core, d), d) for d in HORIZONS},
            'broader': {d: coverage(eligible(frame, d), d) for d in HORIZONS},
            'unique': coverage(unique, 90), 'outside': coverage(outside, 90),
        },
        'largest_component_lineages': int(core90['component'].eq(largest).sum()),
        'competing_incidence': {'core': incidence(core), 'broader': incidence(frame)},
        'associations': {}, 'predictions': {},
    }
    for name, cohort in [('core', core), ('broader', frame)]:
        print(f'Clustered associations: {name}', flush=True)
        result['associations'][name] = associations(cohort)
    for name, cohort in [('core', core90), ('unique', unique), ('outside', outside)]:
        print(f'Held-out prediction: {name}', flush=True)
        result['predictions'][name] = predictions(cohort, workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False, default=int) + '\n', encoding='utf-8')
    print(output, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Fit Paper 3 historical maintenance models.')
    parser.add_argument('--histories', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.histories, args.output, args.workers)


if __name__ == '__main__':
    main()
