"""Extract structural and packaging measures without transmitting file text."""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import yaml
from scipy import stats
from sklearn.feature_extraction.text import HashingVectorizer
from yaml.constructor import ConstructorError
from yaml.tokens import AliasToken, AnchorToken

from experiment import normalized
from histories import DAY, git_command, reader
from inputs import GIT_ENV, cache_path


SEED = 20261016


SCRIPTS = {'.sh', '.bash', '.zsh', '.fish', '.ps1', '.bat', '.cmd', '.py',
           '.rb', '.pl', '.lua', '.js', '.mjs', '.cjs', '.ts'}


EXCLUDED_FOLDERS = {'vendor', 'vendors', 'node_modules', 'venv', '.venv', 'env', '.env',
                    'site-packages', 'third_party'}


def priority(*keys):
    return hashlib.sha256('|'.join(map(str, (SEED, *keys))).encode('utf-8', errors='surrogatepass')).digest()


def json_lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        yield from map(json.loads, stream)


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        try:
            duplicate = len(set(keys)) != len(keys)
        except TypeError:
            duplicate = True
        if duplicate:
            raise ConstructorError(context='duplicate or unsupported YAML mapping key')
        return super().construct_mapping(node, deep=deep)


def yaml_fields(text):
    lines = normalized(text).splitlines(keepends=True)
    if not lines or lines[0].strip() != '---':
        return False, None, text
    boundary = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == '---'), None)
    if boundary is None:
        return False, None, text
    header, body = ''.join(lines[1:boundary]), ''.join(lines[boundary + 1:])
    try:
        if any(isinstance(token, (AliasToken, AnchorToken)) for token in yaml.scan(header)):
            return None, None, body
        mapping = yaml.load(header, Loader=UniqueLoader)
    except (yaml.YAMLError, RecursionError, TypeError, ValueError):
        return False, None, body
    if not isinstance(mapping, dict):
        return False, None, body
    description = mapping.get('description')
    valid = all(isinstance(mapping.get(field), str) and mapping[field].strip()
                for field in ('name', 'description'))
    return valid, description if isinstance(description, str) and description.strip() else None, body


def tree(repo, ref, recursive=False):
    args = ['ls-tree', '-z', '-l']
    if recursive:
        args.append('-r')
    output = subprocess.check_output(git_command(repo, *args, ref), env=GIT_ENV)
    for item in output.split(b'\0'):
        if not item:
            continue
        header, _, path = item.partition(b'\t')
        mode, kind, sha, size = header.split()
        yield mode, kind, sha.decode('ascii'), int(size) if size != b'-' else None, path.decode(
            'utf-8', errors='surrogateescape')


def packaging(repo, commit, path):
    parent = str(PurePosixPath(path).parent)
    ref = commit if parent == '.' else f'{commit}:{parent}'
    entries = list(tree(repo, ref))
    scripts = any(
        (name.casefold() == 'scripts' and kind == b'tree')
        or (mode.startswith(b'100') and PurePosixPath(name).suffix.casefold() in SCRIPTS)
        for mode, kind, _, _, name in entries)
    references = any(
        (kind == b'tree' and name.casefold() in ('references', 'reference'))
        or (mode.startswith(b'100') and name.casefold() in ('references.md', 'reference.md'))
        for mode, kind, _, _, name in entries)
    return scripts, references


def separation(rows, field):
    pairs = [(float(row[field]), row['edits']) for row in rows if row[field] is not None]
    if not pairs:
        return dict(n=0, rho=None)
    x, y = map(np.array, zip(*pairs))
    rho = stats.spearmanr(x, y).statistic
    return dict(n=len(pairs), rho=float(rho) if np.isfinite(rho) else None)


def enrich(histories, clones, output, workers=10):
    one = {}
    for row in json_lines(histories):
        if not row['text'] or not row['text']['characters']:
            continue
        key = priority(row['repo'], row['path'], row['sha'])
        if row['repo'] not in one or key < one[row['repo']][0]:
            one[row['repo']] = (key, row)
    sample = [row for _, row in sorted(one.values(), key=lambda item: item[0])[:2000]]
    vectorizer = HashingVectorizer(analyzer='char_wb', ngram_range=(3, 5), n_features=2**16, alternate_sign=False)

    def fetch(row):
        repo = cache_path(clones, row['repo'])
        with reader(repo) as blobs:
            raw = blobs.text(row['sha'])[:100_000]
        valid, description, body = yaml_fields(raw)
        scripts, references = packaging(repo, row['commit'], row['path'])
        overlap = None
        if description and body.strip():
            vec = vectorizer.transform([description[:6000], body[:12000]])
            overlap = float(vec[0].multiply(vec[1]).sum())
        return dict(core=row['core'], eligible=row['addition'] and row['follow'] >= 90 * DAY,
                    valid=valid, description_length=len(description) if description else None,
                    header=valid, scripts=scripts, references=references, overlap=overlap,
                    edits=row['edit90_count'])

    def python_match(row):
        repo = cache_path(clones, row['repo'])
        files = ((name, sha) for mode, kind, sha, size, name in tree(repo, row['commit'], recursive=True)
                 if kind == b'blob' and mode.startswith(b'100') and size is not None and size <= 50_000
                 and name.casefold().endswith('.py')
                 and not EXCLUDED_FOLDERS.intersection(part.casefold() for part in PurePosixPath(name).parts))
        match = min(files, key=lambda item: priority(row['repo'], row['commit'], item[0]), default=None)
        if not match:
            return None
        with reader(repo) as blobs:
            text = blobs.text(match[1], 50_000)
        if text is None:
            return None
        try:
            comments = sum(token.type == tokenize.COMMENT for token in tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, IndentationError, SyntaxError):
            comments = None
        return (row['text']['characters'], row['text']['lines'], len(text), len(text.splitlines()), comments)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(fetch, sample))
        matched = [item for item in pool.map(python_match, sample[:120]) if item is not None]
    canonical = [row for row in rows if row['core']]
    eligible = [row for row in canonical if row['eligible']]
    result = {
        'selected': len(rows), 'canonical_selected': len(canonical), 'canonical_eligible': len(eligible),
        'header': {scope: {'checked': sum(row['valid'] is not None for row in group),
                           'valid': sum(row['valid'] is True for row in group)}
                   for scope, group in [('core', canonical), ('broader', rows)]},
        'correlations': {key: separation(eligible, key)
                         for key in ('description_length', 'header', 'scripts', 'references', 'overlap')},
        'python_pairs': len(matched),
        'python_medians': dict(zip(('text_characters', 'text_lines', 'python_characters', 'python_lines'),
                                  np.median([row[:4] for row in matched], axis=0).tolist())),
        'tokenized_python': sum(row[4] is not None for row in matched),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineages", type=Path, required=True)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    enrich(args.lineages, args.clones, args.output, args.workers)


if __name__ == "__main__":
    main()
