import argparse
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

import duckdb
import numpy as np
import statsmodels.api as sm
from scipy import stats

from inputs import load_sample, table_paths


SEED = 2027
DAY = 86_400
POSITIVE = (
    'has_requirements', 'has_acceptance_criteria', 'has_success_criteria', 'has_edge_cases',
    'has_dependencies', 'has_purpose', 'has_user_story', 'has_gherkin',
)
PENALTIES = ('is_tiny', 'has_unfilled_placeholder', 'has_lorem', '(n_todo > 0)::INTEGER')
SCRIPT_SUFFIXES = r'\.(sh|bash|zsh|fish|ps1|bat|cmd|py|rb|pl|lua|js|mjs|cjs|ts)$'


def significance(p):
    return float(p) if p > 0 else 0.0


def estimate(y, xs, effect, *, model='linear', weights=None):
    with_intercept = {'intercept': np.ones(len(y)), **{
        key: np.asarray(values, dtype=float) for key, values in xs.items()
    }}
    valid = np.isfinite(y) & np.column_stack(list(map(np.isfinite, with_intercept.values()))).all(axis=1)
    columns = [name for name, values in with_intercept.items()
               if name == 'intercept' or np.ptp(values[valid]) > 0]
    x = np.column_stack([with_intercept[key][valid] for key in columns])
    y = np.asarray(y)[valid]
    if model in ('count', 'binary'):
        family = sm.families.NegativeBinomial(alpha=1) if model == 'count' else sm.families.Binomial()
        fitted = sm.GLM(y, x, family=family).fit(cov_type='HC1')
    elif weights is not None:
        fitted = sm.WLS(y, x, weights=np.asarray(weights)[valid]).fit(cov_type='HC1')
    else:
        fitted = sm.OLS(y, x).fit(cov_type='HC1')
    i = columns.index(effect)
    return {
        'n': len(y), 'beta': float(fitted.params[i]), 'p': significance(fitted.pvalues[i]),
        'ci': fitted.conf_int()[i].tolist(), 'controls': [label for label in columns if label not in (effect, 'intercept')],
    }


def ranks(x, y):
    keep = np.isfinite(y) & np.isfinite(x)
    rho = stats.spearmanr(x[keep], y[keep])
    tau = stats.kendalltau(x[keep], y[keep], variant='b')
    return dict(n=int(keep.sum()), rho=float(rho.statistic), p_rho=significance(rho.pvalue),
                tau=float(tau.statistic), p_tau=significance(tau.pvalue))


def group_summary(values):
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)))


def contrast(outcome, present):
    data = [outcome[(present == flag) & np.isfinite(outcome)] for flag in (True, False)]
    rng = np.random.default_rng(SEED)
    x, y = [rng.choice(group, 50_000, replace=False) if len(group) > 50_000 else group for group in data]
    test = stats.mannwhitneyu(x, y, alternative='two-sided', method='asymptotic')
    return dict(present=group_summary(data[0]), absent=group_summary(data[1]),
                delta=float(2 * test.statistic / (len(x) * len(y)) - 1),
                mann_whitney_p=significance(test.pvalue), tested=[len(x), len(y)])


def balance(matrix, label, weights):
    stats_by_group = []
    for flag in (True, False):
        x, w = matrix[label == flag], weights[label == flag]
        mean = np.average(x, axis=0, weights=w)
        sd2 = np.average((x - mean) ** 2, axis=0, weights=w)
        stats_by_group.append((mean, sd2))
    (mean1, sd1), (mean0, sd0) = stats_by_group
    return np.abs(mean1 - mean0) / np.sqrt((sd1 + sd0) / 2)


def create_views(db, data):
    tables = {
        'g_artifacts': 'gitskills/artifacts/', 'g_repos': 'gitskills/repos/',
        'g_siblings': 'gitskills/artifact_siblings/', 'g_runs': 'gitskills/mining_runs/',
        's_files': 'specmine/spec_files.parquet', 's_kiro': 'specmine/kiro_files.parquet',
        's_features': 'specmine/spec_content_features.parquet',
        's_commits': 'specmine/spec_file_commits.parquet', 's_prs': 'specmine/pull_requests.parquet',
        'a_repos': 'aidev/all_repository.parquet',
    }
    for name, prefix in tables.items():
        db.from_parquet(table_paths(data, prefix)).create_view(name)
    db.execute(r"""
        CREATE MACRO repo_key(val) AS lower(regexp_replace(rtrim(trim(val), '/'), '\.git$', '', 'i'));
        CREATE TEMP TABLE git_portfolio AS
        WITH names AS (
            SELECT repo_key(full_name) AS repo, max(stars) AS git_stars,
                   max(is_fork) AS git_fork, min(trim(full_name)) AS name
            FROM g_repos GROUP BY 1
        ), skills AS (
            SELECT repo_key(repo_full_name) AS repo, count(*) AS skill_count,
                   count(*) FILTER (WHERE dedup_primary = 0) AS duplicates,
                   count(*) FILTER (WHERE composition_fetched = 1) AS measured_compositions,
                   max(has_scripts) FILTER (WHERE composition_fetched = 1) AS native_scripts,
                   min(try_cast(first_commit_at AS TIMESTAMPTZ)) AS earliest_skill
            FROM g_artifacts GROUP BY 1
        )
        SELECT * FROM names LEFT JOIN skills USING (repo);
    """)
    positive = '(' + '+'.join(POSITIVE) + ') / 8.0'
    penalty = '(' + '+'.join(PENALTIES) + ') / 4.0'
    db.execute(f"""
        CREATE TEMP TABLE spec_portfolio AS
        SELECT repo_key(s.repo_name) AS repo, count(*) AS spec_count,
               max(s.repo_stars) AS spec_stars, count(DISTINCT s.spec_tool) AS tool_count,
               avg(s.file_total_commits) AS editing,
               count(s.file_total_commits) AS files_with_commit_count,
               avg((coalesce(s.spec_role, '') = 'archived')::INTEGER) AS archived,
               avg(({positive}) - ({penalty})) AS structure,
               avg({positive}) AS positive_structure,
               count(f.file_url_sha16) AS features_observed,
               min(try_cast(s.file_first_commit_at AS TIMESTAMPTZ)) AS earliest_spec
        FROM s_files s LEFT JOIN s_features f USING (file_url_sha16) GROUP BY 1;
    """)


def verify_strata(db, sample):
    rows = db.execute("""
        WITH spec AS (
            SELECT repo_key(repo_name) AS repo FROM s_files UNION SELECT repo_key(repo_name) FROM s_kiro
        ), agent AS (SELECT DISTINCT repo_key(full_name) AS repo FROM a_repos)
        SELECT g.repo, g.name, 'G' || CASE WHEN spec.repo IS NULL THEN '' ELSE '+S' END
                              || CASE WHEN agent.repo IS NULL THEN '' ELSE '+A' END AS stratum
        FROM git_portfolio g LEFT JOIN spec USING (repo) LEFT JOIN agent USING (repo) ORDER BY repo
    """).fetchall()
    shuffled = {key: [] for key in sample['design']['strata']}
    for key, _, label in rows:
        shuffled[label].append(key)
    rng = random.Random(SEED)
    for key, names in shuffled.items():
        assert len(names) == sample['design']['strata'][key]['population']
        rng.shuffle(names)
    for record in sample['repositories']:
        assert shuffled[record['stratum']][record['rank'] - 1] == record['repository'].lower()


def overlap(db):
    profile = db.execute("""
        SELECT spec_tool AS tool, count(DISTINCT repo_key(s.repo_name)) AS repositories, count(*) AS files
        FROM s_files s JOIN git_portfolio g ON repo_key(s.repo_name) = g.repo
        GROUP BY 1 ORDER BY repositories DESC, tool
    """).fetchall()
    git_rows, = db.execute('SELECT count(*) FROM g_repos').fetchone()
    git_n, = db.execute('SELECT count(*) FROM git_portfolio').fetchone()
    spec_files, = db.execute('SELECT count(*) FROM s_files').fetchone()
    spec_n, = db.execute('SELECT count(*) FROM spec_portfolio').fetchone()
    intersection, = db.execute('SELECT count(*) FROM git_portfolio JOIN spec_portfolio USING (repo)').fetchone()
    raw_normalized, = db.execute("""
        SELECT count(*) FROM g_repos g JOIN spec_portfolio s ON repo_key(g.full_name) = s.repo
    """).fetchone()
    exact, = db.execute("""
        SELECT count(*) FROM (SELECT DISTINCT full_name AS name FROM g_repos)
        JOIN (SELECT DISTINCT repo_name AS name FROM s_files) USING (name)
    """).fetchone()
    kiro_n, kiro_shared = db.execute("""
        SELECT count(*), count(g.repo) FROM (SELECT DISTINCT repo_key(repo_name) AS repo FROM s_kiro)
        LEFT JOIN git_portfolio g USING (repo)
    """).fetchone()
    return dict(git_rows=git_rows, git_repositories=git_n, spec_files=spec_files, spec_repositories=spec_n,
                normalized_overlap=intersection, exact_overlap=exact, joined_inventory_rows=raw_normalized,
                kiro_repositories=kiro_n, kiro_shared=kiro_shared,
                shared_tool_profile=[dict(tool=t, repositories=n, files=f) for t, n, f in profile])


def volume_and_reuse(db):
    joined = db.execute("""
        SELECT g.*, s.spec_count, s.structure, s.positive_structure, s.archived, s.features_observed
        FROM git_portfolio g LEFT JOIN spec_portfolio s USING (repo) ORDER BY g.repo
    """).fetchnumpy()
    a = {k: np.ma.asarray(v, dtype=np.float64).filled(np.nan) for k, v in joined.items()
         if k not in {'repo', 'name', 'earliest_skill'}}
    present = np.isfinite(a['spec_count'])
    skill_count = np.nan_to_num(a['skill_count'])
    log_skills = np.log1p(skill_count)
    star = np.log1p(np.nan_to_num(a['git_stars']))
    fork = np.nan_to_num(a['git_fork'])
    fits = {}
    for metric in ('spec_count', 'structure', 'archived', 'positive_structure'):
        x = {'log_skill_count': log_skills[present], 'log_stars': star[present]}
        if metric == 'spec_count':
            x['fork'] = fork[present]
        y = a[metric][present]
        model = estimate(y, x, 'log_skill_count', model='count' if metric == 'spec_count' else 'linear')
        fits[metric] = {'rank': ranks(log_skills[present], y), 'model': model}
    with_skills = skill_count > 0
    fraction = a['duplicates'][with_skills] / skill_count[with_skills]
    any_duplicate = (fraction > 0).astype(float)
    group = present[with_skills]
    x = dict(spec_present=group, log_stars=star[with_skills],
             fork=fork[with_skills], log_skill_count=log_skills[with_skills])
    adjusted = estimate(any_duplicate, x, 'spec_present', model='binary')
    adjusted['odds_ratio'] = float(np.exp(adjusted['beta']))
    adjusted['odds_ratio_ci'] = np.exp(adjusted['ci']).tolist()
    reuse = {'shares': contrast(fraction, group), 'any_duplicate': contrast(any_duplicate, group),
             'adjusted_odds': adjusted}
    return fits, reuse


def maintenance(db):
    joined = db.execute("""
        SELECT s.*, (g.repo IS NOT NULL) AS skill_present
        FROM spec_portfolio s LEFT JOIN git_portfolio g USING (repo) ORDER BY s.repo
    """).fetchnumpy()
    a = {k: np.ma.asarray(v, dtype=np.float64).filled(np.nan) for k, v in joined.items()
         if k not in {'repo', 'earliest_spec'}}
    group = a['skill_present'] == 1
    controls = dict(log_stars=np.log1p(np.nan_to_num(a['spec_stars'])),
                    spec_count=a['spec_count'], tool_count=a['tool_count'])
    estimates, before, after = maintenance_models(a, group, controls)
    for field in estimates:
        estimates[field]['contrast'] = contrast(a[field], group)
    alternative = {
        'log_stars': controls['log_stars'], 'log_spec_count': np.log1p(a['spec_count']),
        'tool_count': controls['tool_count'],
    }
    sensitivity, _, _ = maintenance_models(a, group, alternative)
    return dict(models=estimates, balance_before=before, balance_after=after,
                log_spec_count_sensitivity=sensitivity, specs_with_commit_count=int(a['files_with_commit_count'].sum()))


def maintenance_models(a, group, controls):
    matrix = np.column_stack(list(controls.values()))
    normalized = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    propensity = sm.GLM(group, sm.add_constant(normalized), family=sm.families.Binomial()).fit().predict()
    weights = np.where(group, 1 - propensity, propensity)
    models = {}
    for field in ('editing', 'archived'):
        y = a[field]
        models[field] = dict(
            adjusted=estimate(y, {'skill_present': group, **controls}, 'skill_present'),
            weighted=estimate(y, {'skill_present': group}, 'skill_present', weights=weights),
        )
    before = dict(zip(controls, balance(matrix, group, np.ones(len(group)))))
    after = dict(zip(controls, balance(matrix, group, weights)))
    return models, before, after


def structure_flags(db):
    keys = (*POSITIVE, *PENALTIES)
    row = db.execute(f"SELECT count(*), {', '.join(f'sum({key})' for key in keys)} FROM s_features").fetchone()
    return dict(files=row[0], marker_counts=dict(zip((*POSITIVE, *PENALTIES[:-1], 'any_todo'), row[1:])))


def signed_lags(values):
    summary = dict(n=len(values), skill_first=int((values < 0).sum()),
                   spec_first=int((values > 0).sum()), ties=int((values == 0).sum()),
                   median_days=float(np.median(values)))
    summary['direction_p'] = float(
        stats.binomtest(summary['skill_first'], summary['n'] - summary['ties']).pvalue)
    summary['wilcoxon_p'] = significance(stats.wilcoxon(values).pvalue)
    return summary


def snapshot_dates(db):
    dt = db.execute("""
        WITH history_min AS (
            SELECT repo_key(c.repo_name) AS repo, min(try_cast(authored_at AS TIMESTAMPTZ)) AS first_history
            FROM s_commits c GROUP BY 1
        )
        SELECT epoch(g.earliest_skill) AS skill_date, epoch(s.earliest_spec) AS file_date,
               epoch(h.first_history) AS log_date
        FROM git_portfolio g JOIN spec_portfolio s USING (repo) LEFT JOIN history_min h USING (repo)
        WHERE g.earliest_skill IS NOT NULL ORDER BY g.repo
    """).fetchnumpy()
    use = lambda key: np.ma.asarray(dt[key], dtype=np.float64).filled(np.nan)
    from_field = (use('skill_date') - use('file_date')) / DAY
    from_history = (use('skill_date') - use('log_date')) / DAY
    both = np.isfinite(from_field) & np.isfinite(from_history)
    return dict(
        first_field=signed_lags(from_field[np.isfinite(from_field)]),
        log_minimum=signed_lags(from_history[np.isfinite(from_history)]),
        legacy_floor=signed_lags(np.floor(from_field[np.isfinite(from_field)])),
        compared_dates=int(both.sum()), date_agreements=int((from_field[both] == from_history[both]).sum()),
    )


def pr_context(db):
    prs = db.execute(f"""
        WITH pr_keys AS (
            SELECT repo_key(repo_name) AS repo, pr_number, max(touches_code) AS cochange
            FROM s_prs WHERE n_spec_files > 0 AND touches_code IS NOT NULL GROUP BY 1, 2
        ), pr_repos AS (
            SELECT repo, count(*) AS n_prs, avg(cochange) AS cochange FROM pr_keys GROUP BY 1
        ), sibling_flags AS (
            SELECT repo_key(repo_full_name) AS repo, 1 AS extension_script
            FROM g_siblings
            WHERE entry_type = 'file' AND regexp_matches(lower(entry_name), '{SCRIPT_SUFFIXES}')
            GROUP BY 1
        )
        SELECT p.*, g.repo IS NOT NULL AS indexed_skill,
               coalesce(g.measured_compositions, 0) > 0 AS composition_observed,
               coalesce(g.native_scripts, 0) AS native_scripts,
               coalesce(s.extension_script, 0) AS extension_script
        FROM pr_repos p LEFT JOIN git_portfolio g USING (repo)
        LEFT JOIN sibling_flags s USING (repo) ORDER BY p.repo
    """).fetchnumpy()
    measured = prs['composition_observed']
    y = prs['cochange'][measured]
    metrics = {}
    for indicator in ('native_scripts', 'extension_script'):
        group = prs[indicator][measured] == 1
        x = dict(script_present=group, log_pr_count=np.log1p(prs['n_prs'][measured]))
        metrics[indicator] = dict(
            contrast=contrast(y, group), adjusted=estimate(y, x, 'script_present'),
            prs_with_flag=int(prs['n_prs'][measured][group].sum()),
            prs_without_flag=int(prs['n_prs'][measured][~group].sum()),
        )
    return dict(total_repos=len(measured), total_distinct_prs=int(prs['n_prs'].sum()),
                with_indexed_skills=int(prs['indexed_skill'].sum()), with_measured_composition=int(measured.sum()),
                compared_prs=int(prs['n_prs'][measured].sum()),
                detector_disagreement=int((prs['native_scripts'][measured] != prs['extension_script'][measured]).sum()),
                metrics=metrics)


def run(data, sample_path, output):
    result = {'software': {'Python': platform.python_version(), **{
        name: version(name) for name in ('duckdb', 'numpy', 'scipy', 'statsmodels', 'pandas')}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={'threads': 4, 'memory_limit': '5GB'}) as db:
        db.execute("SET TimeZone = 'UTC'")
        create_views(db, data)
        verify_strata(db, load_sample(sample_path))
        print('O1 · Public inventory overlap and strata verified', flush=True)
        result['O1'] = overlap(db)
        result['O2'], result['O3'] = volume_and_reuse(db)
        result['structure_flags'] = structure_flags(db)
        print('O2–O3 · Portfolio models and duplicate markers fitted', flush=True)
        result['O4'] = maintenance(db)
        result['O5_snapshot'] = snapshot_dates(db)
        print('O4–O5 · Maintenance and snapshot date comparisons fitted', flush=True)
        result['O6'] = pr_context(db)
        result['collection_end_utc'], = db.execute("""
            SELECT max(try_cast(finished_at AS TIMESTAMPTZ))::VARCHAR FROM g_runs
        """).fetchone()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(output, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Recompute Paper 2 measures from the pinned public Parquet tables.')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.sample, args.output)


if __name__ == '__main__':
    main()
