import argparse
import csv
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from inputs import read_json, table_paths

import duckdb
import matplotlib
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer

matplotlib.use('Agg')
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'resultados'
SEED = 2027


def write_csv(filename, rows):
    if not rows:
        return
    with (RESULTS / filename).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def frequencies(db):
    rows = db.sql('''
        SELECT occurrences, count(*) AS families
        FROM families GROUP BY occurrences ORDER BY occurrences
    ''').fetchall()
    histogram = [{'occurrences': count, 'families': families} for count, families in rows]
    write_csv('o1-frequencias.csv', histogram)
    counts, multiplicities = np.array(rows, dtype=np.int64).T
    all_families = int(multiplicities.sum())
    all_occurrences = int(counts @ multiplicities)
    singleton_count = int(multiplicities[0]) if counts[0] == 1 else 0
    family_share = np.r_[0, np.cumsum(multiplicities)] / all_families
    occurrence_share = np.r_[0, np.cumsum(counts * multiplicities)] / all_occurrences
    gini = 1 - 2 * np.trapezoid(occurrence_share, family_share)
    top = db.sql('SELECT occurrences FROM families ORDER BY occurrences DESC LIMIT 10').fetchall()
    return {
        'occurrences': all_occurrences,
        'families': all_families,
        'singletons': singleton_count,
        'reused_families': all_families - singleton_count,
        'occurrences_in_reused_families': all_occurrences - singleton_count,
        'reused_family_share': 1 - singleton_count / all_families,
        'occurrence_share_in_reused_families': 1 - singleton_count / all_occurrences,
        'gini': float(gini),
        'most_frequent_occurrences': top[0][0],
        'top_ten_occurrences': sum(row[0] for row in top),
    }, family_share, occurrence_share


def publication_context(db):
    counts = db.sql('''
        SELECT count(*) AS reused_families,
               count(*) FILTER (WHERE repository_count > 1) AS multiple_repositories,
               count(*) FILTER (WHERE path_count > 1) AS multiple_relative_paths,
               count(*) FILTER (WHERE parent_label_count > 1) AS multiple_parent_labels
        FROM families WHERE occurrences > 1
    ''')
    context = dict(zip(counts.columns, counts.fetchall()[0]))
    distinct_repositories, = db.sql('''
        SELECT count(DISTINCT a.repo_full_name)
        FROM artifacts a JOIN families f USING (file_sha)
        WHERE f.repository_count > 1
    ''').fetchall()[0]
    median, p90 = db.sql('''
        SELECT quantile_disc(repository_count, 0.50), quantile_disc(repository_count, 0.90)
        FROM families WHERE repository_count > 1
    ''').fetchall()[0]
    context.update(cross_repository_reach=distinct_repositories,
                   median_repositories_per_cross_repository_family=median,
                   p90_repositories_per_cross_repository_family=p90)
    case = db.sql('''
        WITH largest AS (
            SELECT * FROM families ORDER BY repository_count DESC, file_sha LIMIT 1
        )
        SELECT f.file_sha, f.occurrences, f.repository_count, f.path_count,
               f.parent_label_count, max(a.name) AS published_name
        FROM largest f JOIN artifacts a USING (file_sha)
        GROUP BY ALL
    ''')
    cases = [dict(zip(case.columns, row)) for row in case.fetchall()]
    for item in cases:
        placements = db.execute('''
            SELECT repo_full_name, path FROM artifacts WHERE file_sha = ?
            ORDER BY repo_full_name, path
        ''', [item['file_sha']]).fetchall()
        write_csv(f"o2-ocorrencias-{item['file_sha']}.csv",
                  [{'repository': repo, 'path': path} for repo, path in placements])
    context['illustrative_case_candidates'] = cases
    return context


def shared_names(db):
    sample = db.sql('''
        SELECT file_sha, name, substr(content, 1, 4000) AS snippet
        FROM artifacts
        WHERE dedup_primary = 1 AND content_fetched = 1 AND content IS NOT NULL
          AND file_sha >= '00' AND file_sha < '02'
        ORDER BY file_sha
    ''').fetchall()
    groups = defaultdict(list)
    for sha, name, snippet in sample:
        if name is not None and name.strip():
            groups[name.strip().casefold()].append((sha, snippet))
    ranked = sorted(groups, key=lambda name: (-len(groups[name]), name))
    repeated = [name for name in ranked if len(groups[name]) >= 2]
    eligible = [name for name in ranked if len(groups[name]) >= 5]
    results = []
    for name in eligible[:40]:
        documents = [text for _, text in groups[name][:80]]
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=4000)
        vectors = vectorizer.fit_transform(documents)
        similarities = (vectors @ vectors.T).toarray()
        pairwise_similarity = similarities[np.triu_indices(len(documents), k=1)].mean()
        results.append({'name': name, 'definitions': len(groups[name]), 'compared': len(documents),
                        'dispersion': float(1 - pairwise_similarity)})
    write_csv('o3-dispersao.csv', results)
    return {
        'fetched_representatives': len(sample),
        'named_definitions': sum(map(len, groups.values())),
        'normalized_names': len(groups),
        'repeated_names': len(repeated),
        'definitions_with_repeated_name': sum(len(groups[name]) for name in repeated),
        'names_with_at_least_five_definitions': len(eligible),
        'dispersions': results,
    }


def robust_regression(length, occurrences):
    sample_size = min(300_000, len(length))
    index = np.random.RandomState(SEED).choice(len(length), sample_size, replace=False)
    x = np.log1p(length[index])
    y = np.log1p(occurrences[index])
    centered = x - x.mean()
    sum_squares = centered @ centered
    slope = float(centered @ (y - y.mean()) / sum_squares)
    residual = y - y.mean() - centered * slope
    score = centered * residual
    standard_error = float(np.sqrt((sample_size / (sample_size - 2)) * (score @ score)) / sum_squares)
    return {
        'n': sample_size,
        'seed': SEED,
        'beta': slope,
        'standard_error_hc1': standard_error,
        'p_value': float(2 * stats.t.sf(abs(slope / standard_error), sample_size - 2)),
        'doubling_effect_percent': float(100 * np.expm1(slope * np.log(2))),
    }


def correlation_result(coefficient, result):
    output = {coefficient: float(result.statistic), 'p_value': float(result.pvalue)}
    if result.pvalue == 0:
        output.update(p_value=None, p_value_display='< 0.001',
                      p_value_note='The numerical calculation underflowed.')
    return output


def length_and_reuse(db):
    values = db.sql('''
        SELECT body_chars, occurrences FROM families
        WHERE body_chars IS NOT NULL ORDER BY file_sha
    ''').fetchnumpy()
    length = np.asarray(values['body_chars'])
    occurrences = np.asarray(values['occurrences'])
    spearman = stats.spearmanr(length, occurrences)
    kendall = stats.kendalltau(length, occurrences, variant='b')
    length_order = np.argsort(length, kind='stable')
    deciles = []
    for number, index in enumerate(np.array_split(length_order, 10), 1):
        deciles.append({
            'decile': number, 'families': len(index),
            'median_body_chars': float(np.median(length[index])),
            'median_occurrences': float(np.median(occurrences[index])),
            'reused_percent': float(100 * np.mean(occurrences[index] > 1)),
        })
    write_csv('o4-decis.csv', deciles)
    return {
        'n': len(length),
        'missing_body_chars': db.execute('SELECT count(*) FROM families WHERE body_chars IS NULL').fetchone()[0],
        'spearman': correlation_result('rho', spearman),
        'kendall': correlation_result('tau_b', kendall),
        'regression': robust_regression(length, occurrences),
        'deciles': deciles,
    }


def render_figure(gini, shares, cumulative, deciles):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.0), layout='constrained')
    lorenz, reuse = axes
    lorenz.plot(100 * shares, 100 * cumulative, color='#173a62', linewidth=2)
    lorenz.plot([0, 100], [0, 100], '--', color='#758296', linewidth=1, label='Equal counts')
    lorenz.set(xlim=(0, 100), ylim=(0, 100), xlabel='Content families, cumulative (%)',
               ylabel='Occurrences, cumulative (%)', title=f'(a) Lorenz curve · Gini = {gini:.3f}')
    lorenz.legend(loc='upper left', frameon=False)
    x = [row['decile'] for row in deciles]
    y = [row['reused_percent'] for row in deciles]
    reuse.plot(x, y, 'o-', color='#126a61', linewidth=2)
    top = int(np.argmax(y))
    reuse.annotate(f'{y[top]:.2f}%', (x[top], y[top]), xytext=(7, 4), textcoords='offset points')
    reuse.set(xticks=x, ylim=(0, 35), xlabel='Body-size decile (1 = shortest)',
              ylabel='Reused contents (%)', title='(b) Reuse by body length')
    for ax in axes:
        ax.grid(axis='y', color='#e5e9ef')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(RESULTS / 'figura-2-rq1.png', dpi=250)
    plt.close(fig)


def main():
    global RESULTS
    parser = argparse.ArgumentParser(description='Recompute RQ1 from the public GitSkills release.')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    RESULTS = args.output.resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    files = table_paths(args.data.resolve(), 'gitskills/artifacts/')
    pin = next(row for row in read_json(ROOT / 'datasets.json') if row['dataset'] == 'mvaccargiu/gitskills')
    manifest = {'source': f"https://huggingface.co/datasets/{pin['dataset']}/tree/{pin['revision']}"}
    with duckdb.connect(config={'threads': 4, 'memory_limit': '5GB', 'temp_directory': str(RESULTS / '.duckdb-temp')}) as db:
        db.from_parquet(files).create_view('artifacts')
        db.execute('''
            CREATE TEMP TABLE families AS
            SELECT file_sha, count(*) AS occurrences,
                   count(DISTINCT repo_full_name) AS repository_count,
                   count(DISTINCT path) AS path_count,
                   count(DISTINCT regexp_extract(path, '(?:^|/)([^/]+)/[^/]+$', 1)) AS parent_label_count,
                   coalesce(max(body_chars) FILTER (WHERE dedup_primary = 1),
                            max(body_chars) FILTER (WHERE content_fetched = 1)) AS body_chars
            FROM artifacts
            WHERE file_sha IS NOT NULL AND file_sha <> ''
            GROUP BY file_sha
        ''')
        print('O1 · Reuse frequencies', flush=True)
        reuse, shares, cumulative = frequencies(db)
        print('O2 · Publication contexts', flush=True)
        publication = publication_context(db)
        print('O3 · Names and lexical dispersion', flush=True)
        names = shared_names(db)
        print('O4 · Body length and reuse', flush=True)
        length = length_and_reuse(db)
    render_figure(reuse['gini'], shares, cumulative, length['deciles'])
    result = {'source': manifest['source'], 'software': {'python': platform.python_version(), **{
        name: version(name) for name in ('duckdb', 'numpy', 'scipy', 'scikit-learn', 'matplotlib')
    }}, 'O1': reuse, 'O2': publication, 'O3': names, 'O4': length}
    (RESULTS / 'rq1.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(RESULTS / 'rq1.json')


if __name__ == '__main__':
    main()
