import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
REPOSITORY = re.compile(r'[A-Za-z0-9-]+/[A-Za-z0-9_.-]+')
COMMIT = re.compile(r'(?:[a-f0-9]{40}|[a-f0-9]{64})')
NETWORK_GIT = ['git', '-c', 'credential.helper=', '-c', 'credential.interactive=never',
               '-c', 'http.version=HTTP/1.1']
GIT_ENV = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GIT_LFS_SKIP_SMUDGE': '1',
           'GIT_OPTIONAL_LOCKS': '0', 'GIT_NO_LAZY_FETCH': '1'}


def cache_path(directory, repository):
    name = hashlib.sha256(repository.lower().encode()).hexdigest()[:24]
    return directory / f'{name}.git'


def read_json(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        return json.load(stream)


def load_sample(path):
    sample = read_json(path)
    records = sample['repositories']
    if not records or len({item['repository'].casefold() for item in records}) != len(records):
        raise ValueError('The sample must contain distinct repositories.')
    for item in records:
        if (not REPOSITORY.fullmatch(item['repository']) or not item['refs']
                or not all(COMMIT.fullmatch(tip) for tip in item['refs'])):
            raise ValueError(f"Invalid repository name or pinned tips: {item['repository']}")
    return sample


def fetch_tables(data_root, *, workers=8):
    manifest = read_json(ROOT / 'datasets.json')

    def acquire(entry):
        target = data_root / entry['local']
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size == entry['bytes']:
            with target.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() == entry['sha256']:
                    return
        url = f"https://huggingface.co/datasets/{entry['dataset']}/resolve/{entry['revision']}/{quote(entry['path'])}"
        partial = target.with_suffix('.parquet.part')
        subprocess.run(
            ['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '3',
             '--retry-all-errors', '--connect-timeout', '25', '--max-time', '900',
             '--output', str(partial), url + '?download=true'],
            check=True,
        )
        with partial.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != entry['sha256'] or partial.stat().st_size != entry['bytes']:
            raise ValueError(f"SHA-256 or size mismatch: {entry['local']}")
        partial.replace(target)
        print(f"Downloaded and verified {entry['local']}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(acquire, manifest):
            pass


def missing_commits(path, tips):
    result = subprocess.run(
        ['git', '--no-replace-objects', '-C', str(path),
         'cat-file', '--batch-check=%(objectname) %(objecttype)'],
        input='\n'.join(tips) + '\n', text=True, capture_output=True,
        check=True, timeout=120, env=GIT_ENV,
    )
    present = {line.removesuffix(' commit') for line in result.stdout.splitlines() if line.endswith(' commit')}
    return sorted(set(tips) - present)


def restore_cache(sample, clones, *, workers=10):
    clones.mkdir(parents=True, exist_ok=True)

    def restore(record):
        name, tips = record['repository'], record['refs']
        path = cache_path(clones, name)
        url = f'https://github.com/{name}.git'
        if not path.is_dir():
            with tempfile.TemporaryDirectory(dir=clones) as temporary:
                new = Path(temporary) / 'bare'
                subprocess.run(
                    [*NETWORK_GIT, 'clone', '--bare', '--no-local', '--quiet', url, str(new)],
                    check=True, timeout=2400, env=GIT_ENV,
                )
                new.replace(path)
        missing = missing_commits(path, tips)
        for first in range(0, len(missing), 100):
            subprocess.run(
                [*NETWORK_GIT, '-C', str(path), 'fetch', '--no-tags', '--no-recurse-submodules',
                 '--no-write-fetch-head', url, *missing[first:first + 100]],
                check=True, timeout=600, env=GIT_ENV,
            )
        if missing and missing_commits(path, tips):
            raise FileNotFoundError(f'Pinned commit unavailable: {name}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(restore, sample['repositories']), 1):
            if index % 100 == 0 or index == len(sample['repositories']):
                print(f"Git histories checked: {index:,}/{len(sample['repositories']):,}", flush=True)


def table_paths(root, prefix):
    entries = [root / row['local'] for row in read_json(ROOT / 'datasets.json')
               if row['local'].startswith(prefix)]
    missing = [path.name for path in entries if not path.is_file()]
    if not entries or missing:
        raise FileNotFoundError(f'Public inputs for {prefix}: missing {len(missing)} files. Run fetch_tables.')
    return [str(path) for path in entries]


def verify_frame(data, sample):
    import duckdb

    prefixes = {
        'gitskills': 'gitskills/repos/', 'specmine': 'specmine/spec_files.parquet',
        'kiro': 'specmine/kiro_files.parquet', 'aidev': 'aidev/all_repository.parquet',
    }
    with duckdb.connect() as db:
        for name, prefix in prefixes.items():
            db.from_parquet(table_paths(data, prefix)).create_view(name)
        rows = db.execute("""
            WITH g AS (SELECT DISTINCT lower(trim(full_name)) AS name FROM gitskills),
                 s AS (SELECT lower(trim(repo_name)) AS name FROM specmine
                       UNION SELECT lower(trim(repo_name)) FROM kiro),
                 a AS (SELECT DISTINCT lower(trim(full_name)) AS name FROM aidev)
            SELECT g.name, 'G' || CASE WHEN s.name IS NULL THEN '' ELSE '+S' END
                               || CASE WHEN a.name IS NULL THEN '' ELSE '+A' END
            FROM g LEFT JOIN s USING (name) LEFT JOIN a USING (name) ORDER BY g.name
        """).fetchall()
    design = sample['design']
    queues = {key: [] for key in design['strata']}
    for name, stratum in rows:
        if name and REPOSITORY.fullmatch(name):
            queues[stratum].append(name)
    rng = random.Random(design['seed'])
    for key, queue in queues.items():
        assert len(queue) == design['strata'][key]['population']
        rng.shuffle(queue)
    for record in sample['repositories']:
        assert queues[record['stratum']][record['rank'] - 1] == record['repository'].lower()
    return len(rows)
