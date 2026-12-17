import argparse
import csv
import gzip
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fnmatch import translate
from functools import lru_cache
from pathlib import Path, PurePosixPath


END_OF_COLLECTION = datetime.fromisoformat('2026-07-20T22:26:56.553671+00:00').timestamp()
EMPTY_BLOBS = {
    'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391',
    '473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813',
}


@dataclass(frozen=True)
class Event:
    repository: str
    commit: str
    author_time: int
    status: str
    old_path: str
    new_path: str
    old_blob: str
    new_blob: str


def git_command(path, *arguments):
    return ['git', '--no-replace-objects', '-C', str(path), *arguments]


def read_fields(stream):
    trailing = b''
    while chunk := stream.read(128 * 1024):
        *fields, trailing = (trailing + chunk).split(b'\0')
        yield from fields
    if trailing:
        raise ValueError('Saída Git interrompida antes do fim de um registro.')


def events_for_repo(spec, manifest_dir, broader_pattern):
    repo = spec['repository']
    path = (manifest_dir / spec['path']).resolve(strict=True)
    refs = spec.get('refs')
    if refs is not None and (not refs or any(not re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', ref) for ref in refs)):
        raise ValueError(f'Use hashes de commits completos em refs para {repo}.')
    command = git_command(path, 'log', '--format=%x00%x01%H%x00%at%x00', '--raw', '-z',
                          '--no-abbrev', '--find-renames=50%', '--root', '--diff-merges=off',
                          '--no-show-signature', '--no-notes', '--no-ext-diff', '--no-textconv',
                          '--stdin' if refs else '--all', '--')
    environment = {**os.environ, 'GIT_NO_LAZY_FETCH': '1', 'GIT_OPTIONAL_LOCKS': '0'}
    events = []
    with subprocess.Popen(command, stdin=subprocess.PIPE if refs else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, env=environment) as process:
        fields = read_fields(process.stdout)
        commit = None
        try:
            if refs:
                process.stdin.write(('\n'.join(refs) + '\n').encode('ascii'))
                process.stdin.close()
            for field in fields:
                header = field.lstrip(b'\n')
                if header.startswith(b'\x01'):
                    commit = header[1:].decode('ascii')
                    author_time = int(next(fields))
                elif header.startswith(b':') and commit:
                    old_mode, new_mode, old_sha, new_sha, raw_status = header[1:].decode('ascii').split()
                    status = raw_status[0]
                    first = next(fields).decode('utf-8', errors='surrogateescape')
                    second = (next(fields).decode('utf-8', errors='surrogateescape')
                              if status in {'R', 'C'} else first)
                    old_path = '' if status == 'A' else first
                    new_path = '' if status == 'D' else second
                    paths = [name.casefold() for name in (old_path, new_path) if name]
                    core = any(name.rsplit('/', 1)[-1] == 'skill.md' for name in paths)
                    broad = core or (broader_pattern and any(broader_pattern.match(name) for name in paths))
                    if broad:
                        event = Event(repo, commit, author_time, status, old_path, new_path,
                                      old_sha if old_mode.startswith('100') else '',
                                      new_sha if new_mode.startswith('100') else '')
                        events.append((core, event))
                elif header:
                    raise ValueError(f'Registro Git inesperado em {repo}.')
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise RuntimeError(f'Falha ao ler o Git de {repo}.')
    return repo, path, events


@lru_cache(maxsize=4096)
def read_blob(path, sha):
    environment = {**os.environ, 'GIT_NO_LAZY_FETCH': '1', 'GIT_OPTIONAL_LOCKS': '0'}
    return subprocess.check_output(git_command(path, 'cat-file', 'blob', sha), env=environment)


def normalized_sections(raw):
    lines = raw.replace(b'\r\n', b'\n').replace(b'\r', b'\n').split(b'\n')
    header = []
    if lines[0].removeprefix(b'\xef\xbb\xbf') == b'---' and b'---' in lines[1:]:
        end = lines.index(b'---', 1) + 1
        header, lines = lines[:end], lines[end:]
    return tuple(line for line in header if line.strip()), tuple(line for line in lines if line.strip())


def is_nonempty(blob):
    return bool(blob) and blob not in EMPTY_BLOBS


def reuse_by_artifact_type(events, globs, script_extensions):
    """Count distinct version blobs and cross-repository matches per endpoint type."""
    skill_directories = {'skills/*', '*/skills/*'}
    instructions = re.compile('|'.join(translate(glob) for glob in globs if glob not in skill_directories))
    extensions = set(script_extensions)
    first_repositories = {kind: {} for kind in ('skill_md', 'agent_guidance', 'skill_script', 'skill_resource')}
    shared_blobs = {kind: set() for kind in first_repositories}

    @lru_cache(maxsize=16_384)
    def artifact_type(path):
        path = path.casefold()
        if path.rsplit('/', 1)[-1] == 'skill.md':
            return 'skill_md'
        if instructions.fullmatch(path):
            return 'agent_guidance'
        if 'skills' in path.split('/')[:-1]:
            return 'skill_script' if PurePosixPath(path).suffix in extensions else 'skill_resource'
        return None

    for event in events:
        for path, blob in ((event.old_path, event.old_blob), (event.new_path, event.new_blob)):
            if not is_nonempty(blob) or (kind := artifact_type(path)) is None:
                continue
            first = first_repositories[kind].setdefault(blob, event.repository)
            if first != event.repository:
                shared_blobs[kind].add(blob)

    return {
        kind: {
            'nonempty_versions': len(versions),
            'shared_versions': len(shared_blobs[kind]),
            'shared_version_share': len(shared_blobs[kind]) / len(versions) if versions else 0,
        }
        for kind, versions in first_repositories.items()
    }


def genealogy(events, repos, compare_bodies=False):
    versions = defaultdict(set)
    successors = defaultdict(dict)
    for event in events:
        old, new = event.old_blob, event.new_blob
        for blob in (old, new):
            if is_nonempty(blob):
                versions[blob].add(event.repository)
        if is_nonempty(old) and is_nonempty(new) and old != new:
            successors[old].setdefault(new, {}).setdefault(event.repository, event)
    divergent = {
        ancestor: edges for ancestor, edges in successors.items()
        if len(edges) > 1 and len(set().union(*(refs.keys() for refs in edges.values()))) > 1
    }
    shared = sum(len(found) > 1 for found in versions.values())
    result = {'nonempty_versions': len(versions), 'shared_versions': shared,
              'shared_version_share': shared / len(versions) if versions else 0,
              'divergent_ancestors': len(divergent)}
    pairs = []
    if compare_bodies:
        families_with_distinct_bodies = 0
        for ancestor, edges in sorted(divergent.items()):
            bodies = set()
            for successor, evidence in sorted(edges.items()):
                event = evidence[min(evidence)]
                repository = repos[event.repository]
                old_header, old_body = normalized_sections(read_blob(repository, ancestor))
                new_header, new_body = normalized_sections(read_blob(repository, successor))
                bodies.add(new_body)
                change = 'blank_lines_or_endings'
                if old_body != new_body:
                    change = 'nonblank_body'
                elif old_header != new_header:
                    change = 'header_only'
                pairs.append({'ancestor': ancestor, 'successor': successor, 'change': change,
                              'repository': event.repository, 'commit': event.commit,
                              'old_path': event.old_path, 'new_path': event.new_path})
            families_with_distinct_bodies += len(bodies) > 1
        result.update(pairs=len(pairs), pair_types=dict(Counter(row['change'] for row in pairs)),
                      families_with_distinct_successor_bodies=families_with_distinct_bodies)
        if divergent:
            def example_order(ancestor):
                edges = divergent[ancestor]
                repositories = set().union(*(evidence.keys() for evidence in edges.values()))
                return -len(edges), -len(repositories), ancestor

            example = min(divergent, key=example_order)
            result['illustrative_ancestor'] = example
            result['illustrative_pairs'] = [row for row in pairs if row['ancestor'] == example]
    return result, pairs


def path_changes(events):
    available = Counter(event.status for event in events)
    before = [event for event in events if event.author_time <= END_OF_COLLECTION]
    boundary = Counter(event.status for event in before)
    added = Counter((event.repository, event.commit, event.new_blob) for event in events
                    if event.status == 'A' and is_nonempty(event.new_blob))
    deleted = Counter((event.repository, event.commit, event.old_blob) for event in events
                      if event.status == 'D' and is_nonempty(event.old_blob))
    return {'pre_boundary_events': len(before),
            'pre_boundary_repositories': len({event.repository for event in before}),
            'pre_boundary_renames': boundary['R'], 'pre_boundary_deletions': boundary['D'],
            'pre_boundary_rename_percent': 100 * boundary['R'] / len(before) if before else 0,
            'pre_boundary_deletion_percent': 100 * boundary['D'] / len(before) if before else 0,
            'available_events': len(events),
            'available_repositories': len({event.repository for event in events}),
            'available_renames': available['R'], 'available_deletions': available['D'],
            'same_blob_delete_add_pairs': sum((added & deleted).values())}


def lexical_pilot(events, repos, config):
    patterns = {name: re.compile(expression) for name, expression in config['cues'].items()}
    extensions = {suffix.casefold() for suffix in config['script_extensions']}
    fence = re.compile(config['fence_regex'])
    introduced = Counter()
    code_context = Counter()
    flagged = flagged_in_context = binary_skipped = 0
    rows = []
    for event in events:
        if not (is_nonempty(event.old_blob) and is_nonempty(event.new_blob) and event.old_blob != event.new_blob):
            continue
        repository = repos[event.repository]
        old_bytes = read_blob(repository, event.old_blob)
        new_bytes = read_blob(repository, event.new_blob)
        if b'\0' in old_bytes[:8000] or b'\0' in new_bytes[:8000]:
            binary_skipped += 1
            continue
        old = old_bytes.decode('utf-8', errors='replace')
        new = new_bytes.decode('utf-8', errors='replace')
        matched = [name for name, pattern in patterns.items() if not pattern.search(old) and pattern.search(new)]
        in_context = bool(fence.search(new) or PurePosixPath(event.new_path).suffix.casefold() in extensions)
        flagged += bool(matched)
        introduced.update(matched)
        if in_context:
            code_context.update(matched)
            flagged_in_context += bool(matched)
        rows.append({'order': len(rows) + 1, 'repository': event.repository, 'commit': event.commit,
                     'author_utc': datetime.fromtimestamp(event.author_time, timezone.utc).isoformat(),
                     'old_blob': event.old_blob, 'new_blob': event.new_blob, 'new_path': event.new_path,
                     'with_code_context': in_context, 'introduced_cues': '|'.join(matched)})
        if len(rows) == 1500:
            break
    return {
        'examined': len(rows), 'with_introduced_cue': flagged,
        'with_introduced_cue_percent': 100 * flagged / len(rows) if rows else 0,
        'with_code_context': sum(row['with_code_context'] for row in rows),
        'with_code_context_and_cue': flagged_in_context,
        'repositories': len({row['repository'] for row in rows}),
        'binary_pairs_skipped': binary_skipped,
        'counts_by_cue': {name: introduced[name] for name in patterns},
        'code_context_by_cue': {name: code_context[name] for name in patterns},
    }, rows


def write_csv(path, rows, fieldnames):
    with path.open('w', newline='', encoding='utf-8', errors='backslashreplace') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='Reconstitui O5–O7 a partir de repositórios Git locais.')
    parser.add_argument('manifest', type=Path, help='JSON com os repositórios em ordem de extração.')
    parser.add_argument('--output', type=Path, required=True, help='Diretório da execução histórica.')
    parser.add_argument('--workers', type=int, default=4, help='Quantidade de processos Git concorrentes.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers deve ser positivo.')
    if args.output.exists():
        parser.error('Escolha um diretório de saída novo para preservar a execução anterior.')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    specs = manifest['repositories']
    if not specs or len({item['repository'].casefold() for item in specs}) != len(specs):
        parser.error('Informe uma lista não vazia de repositórios distintos.')
    globs = [glob.casefold() for glob in manifest.get('broader_path_globs', [])]
    if 'pilot' in manifest and not globs:
        parser.error('O piloto exige os padrões do escopo amplo em broader_path_globs.')
    repos = {}
    core = []
    broad = []
    per_repository = []
    broad_pattern = re.compile('|'.join(map(translate, globs))) if globs else None
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        extracted = pool.map(lambda spec: events_for_repo(spec, args.manifest.parent, broad_pattern), specs)
        for spec, (repo, path, records) in zip(specs, extracted):
            repos[repo] = path
            core_records = [event for is_core, event in records if is_core]
            core.extend(core_records)
            if globs:
                broad.extend(event for _, event in records)
            per_repository.append({'repository': repo, 'stratum': spec.get('stratum', ''),
                                   **path_changes(core_records)})
            if len(repos) % 100 == 0 or len(repos) == len(specs):
                print(f'Extração Git: {len(repos)}/{len(specs)}', flush=True)
    print('O5 · Genealogia e comparação de corpos', flush=True)
    core_genealogy, pairs = genealogy(core, repos, compare_bodies=True)
    result = {'status': 'historical_reconstruction', 'repositories': len(repos),
              'boundary_utc': datetime.fromtimestamp(END_OF_COLLECTION, timezone.utc).isoformat(),
              'git': subprocess.check_output(['git', '--version'], text=True).strip(),
              'workers': args.workers,
              'O5': {'core': core_genealogy,
                     'core_pre_boundary': genealogy(
                         (event for event in core if event.author_time <= END_OF_COLLECTION), repos)[0]},
              'O7': {'core': path_changes(core)}}
    if globs:
        result['O5']['broader'] = genealogy(broad, repos)[0]
        result['O5']['broader_pre_boundary'] = genealogy(
            (event for event in broad if event.author_time <= END_OF_COLLECTION), repos)[0]
        result['O7']['broader'] = path_changes(broad)
    pilot_rows = []
    if 'pilot' in manifest:
        result['O5']['by_artifact_type'] = reuse_by_artifact_type(
            broad, globs, (suffix.casefold() for suffix in manifest['pilot']['script_extensions']))
        print('O6 · Piloto lexical', flush=True)
        result['O6'], pilot_rows = lexical_pilot(broad, repos, manifest['pilot'])

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'rq2.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    write_csv(args.output / 'o5-pares.csv', pairs,
              ['ancestor', 'successor', 'change', 'repository', 'commit', 'old_path', 'new_path'])
    if pilot_rows:
        write_csv(args.output / 'o6-piloto.csv', pilot_rows, list(pilot_rows[0]))
    write_csv(args.output / 'o7-por-repositorio.csv', per_repository, list(per_repository[0]))
    with gzip.open(args.output / 'eventos.jsonl.gz', 'wt', encoding='utf-8', compresslevel=5) as stream:
        core_set = set(core)
        for event in broad if globs else core:
            stream.write(json.dumps({'core': event in core_set, **asdict(event)}) + '\n')
    (args.output / 'manifesto-executado.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
