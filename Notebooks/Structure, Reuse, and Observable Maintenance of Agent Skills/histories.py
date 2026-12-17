import argparse
import bisect
import gzip
import itertools
import json
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fnmatch import translate
from pathlib import Path

from inputs import GIT_ENV, cache_path, load_sample


DAY = 86_400
CUTOFF = int(datetime(2026, 10, 16, 23, 59, 59, tzinfo=timezone.utc).timestamp())
TEXT_BYTE_LIMIT = 400_000
CHAR_LIMIT = 100_000
OPERATIONS = {'A', 'M', 'R', 'D'}
HEADING = re.compile(r'^[ \t]{0,3}#{1,6}[ \t]+\S', re.MULTILINE)
FENCE = re.compile(r'^[ \t]{0,3}(?:\x60{3,}|~{3,})', re.MULTILINE)
LINK = re.compile(r'!?\[[^\]\n]+\]\([^)]+\)|https?://[^\s<>()]+', re.IGNORECASE)
TODO = re.compile(r'\bTODO\b', re.IGNORECASE)


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        ancestor = self.parent.setdefault(item, item)
        while ancestor != item:
            item, ancestor = ancestor, self.parent[ancestor]
        return item

    def join(self, left, right):
        first, second = self.find(left), self.find(right)
        if first != second:
            self.parent[max(first, second)] = min(first, second)


@dataclass(frozen=True, slots=True)
class Event:
    repository: str
    commit: str
    author_time: int
    status: str
    old_path: str
    new_path: str
    old_blob: str
    new_blob: str


def is_core(path):
    return path.rsplit('/', 1)[-1].casefold() == 'skill.md'


def git_command(path, *args):
    return ['git', '--no-replace-objects', '-C', str(path), *args]


def fields(stream):
    remainder = b''
    while block := stream.read(256 * 1024):
        *items, remainder = (remainder + block).split(b'\0')
        yield from items
    if remainder:
        raise ValueError('Incomplete Git raw log record.')


def extract_events(repo, repo_path, refs, broader):
    command = git_command(repo_path, 'log', '--format=%x00%x01%H%x00%at%x00', '--raw', '-z',
                          '--no-abbrev', '--find-renames=50%', '--root', '--diff-merges=off',
                          '--no-show-signature', '--no-notes', '--no-ext-diff', '--no-textconv', '--stdin', '--')
    events = []
    commit, timestamp = None, None
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=GIT_ENV) as process:
        try:
            process.stdin.write(('\n'.join(refs) + '\n').encode('ascii'))
            process.stdin.close()
            output = fields(process.stdout)
            for item in output:
                item = item.lstrip(b'\n')
                if item.startswith(b'\x01'):
                    commit = item[1:].decode('ascii')
                    timestamp = int(next(output))
                elif item.startswith(b':') and commit:
                    old_mode, new_mode, old, new, code = item[1:].decode('ascii').split()
                    status = code[0]
                    first = next(output).decode('utf-8', errors='surrogateescape')
                    second = next(output).decode('utf-8', errors='surrogateescape') if status in {'R', 'C'} else first
                    if status not in OPERATIONS or timestamp > CUTOFF:
                        continue
                    old_path, new_path = ('' if status == 'A' else first), ('' if status == 'D' else second)
                    if any(is_core(path) or broader.fullmatch(path.casefold()) for path in (old_path, new_path) if path):
                        events.append(Event(repo, commit, timestamp, status, old_path, new_path,
                                            old if old_mode.startswith('100') else '',
                                            new if new_mode.startswith('100') else ''))
                elif item:
                    raise ValueError(f'Unexpected Git status in {repo}.')
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise RuntimeError(f'Git history extraction failed for {repo}.')
    return events


class BlobReader:
    def __init__(self, process):
        self.process = process

    def request(self, verb, sha):
        self.process.stdin.write(f'{verb} {sha}\n'.encode('ascii'))
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) == 2 and header[-1] == b'missing':
            return None
        if len(header) != 3:
            raise ValueError('Invalid Git cat-file batch response.')
        if header[1] != b'blob':
            return None
        return int(header[2])

    def text(self, sha, limit=TEXT_BYTE_LIMIT):
        size = self.request('info', sha)
        if size is None or size > limit:
            return None
        assert self.request('contents', sha) == size
        data = self.process.stdout.read(size)
        assert len(data) == size and self.process.stdout.read(1) == b'\n'
        if b'\0' in data:
            return None
        try:
            return data.decode('utf-8-sig')
        except UnicodeDecodeError:
            return None


@contextmanager
def reader(repo_path):
    command = git_command(repo_path, 'cat-file', '--batch-command')
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=GIT_ENV) as process:
        try:
            yield BlobReader(process)
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f'Git blob reading failed in {repo_path.name}.')


def features(raw):
    if raw is None:
        return None
    content = raw[:CHAR_LIMIT]
    words = len(content.split())
    scale = 100 / max(words, 1)
    return {
        'words': words, 'headings': len(HEADING.findall(content)) * scale,
        'fences': len(FENCE.findall(content)) * scale, 'links': len(LINK.findall(content)) * scale,
        'todo': bool(TODO.search(content)), 'characters': len(content), 'lines': len(content.splitlines()),
        'truncated': len(raw) > CHAR_LIMIT,
    }


def group_lineages(events):
    connected = Components()
    nodes = []
    for event in events:
        left = (event.old_path, event.old_blob) if event.old_blob else None
        right = (event.new_path, event.new_blob) if event.new_blob else None
        if event.status in {'M', 'R'} and left and right:
            connected.join(left, right)
        nodes.append(right or left)
    histories = defaultdict(list)
    for event, node in zip(events, nodes):
        if node:
            histories[connected.find(node)].append(event)
    return histories.values()


def summarise_repo(repository, repo_path, events):
    if not events:
        return []
    ordered_commits = sorted({(row.author_time, row.commit) for row in events})
    calendar = [timestamp for timestamp, _ in ordered_commits]
    rows, measured = [], {}
    with reader(repo_path) as blobs:
        for series in group_lineages(events):
            timeline = sorted(series, key=lambda row: (
                row.author_time, row.status != 'A', row.commit, row.new_path, row.new_blob))
            baseline = next((row for row in timeline if row.new_blob and row.status != 'D'), None)
            if baseline is None:
                continue
            start = baseline.author_time
            deletion = next((row.author_time for row in timeline
                             if row.status == 'D' and row.author_time > start), None)
            edits = [row for row in timeline if row.status in {'M', 'R'}
                     and row.old_blob and row.new_blob and row.old_blob != row.new_blob
                     and start < row.author_time and (deletion is None or row.author_time < deletion)]
            if baseline.new_blob not in measured:
                measured[baseline.new_blob] = features(blobs.text(baseline.new_blob))
            rows.append({
                'repo': repository, 'path': baseline.new_path, 'sha': baseline.new_blob,
                'commit': baseline.commit, 'start': start, 'follow': calendar[-1] - start,
                'deleted': deletion - start if deletion is not None else None,
                'first_edit': edits[0].author_time - start if edits else None,
                'edit90_count': sum(row.author_time - start <= 90 * DAY for row in edits),
                'addition': baseline.status == 'A', 'core': is_core(baseline.new_path),
                'age': (start - calendar[0]) / DAY,
                'activity': bisect.bisect_left(calendar, start) - bisect.bisect_left(calendar, start - 90 * DAY),
                'text': measured[baseline.new_blob],
                'example': asdict(edits[0]) if edits else None,
            })
    return rows


def archived_events(path):
    def parse(line):
        row = json.loads(line)
        row.pop('core', None)
        return Event(**row)

    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        kept = (row for row in map(parse, stream) if row.status in OPERATIONS and row.author_time <= CUTOFF)
        for repository, group in itertools.groupby(kept, lambda row: row.repository.casefold()):
            yield repository, list(group)


def collect(sample_file, clones, output, workers=12, events_file=None):
    sample = load_sample(sample_file)
    records = sample['repositories']
    globs = re.compile('|'.join(translate(item.casefold()) for item in sample['broader_path_globs']))
    archive = iter(archived_events(events_file)) if events_file else None
    archived = next(archive, None) if archive is not None else None

    def work():
        nonlocal archived
        for spec in records:
            name = spec['repository']
            from_archive = None
            if archive is not None:
                from_archive = []
                if archived and archived[0] == name.casefold():
                    from_archive = archived[1]
                    archived = next(archive, None)
            yield spec, from_archive
        if archived is not None:
            raise ValueError('Event archive repository order does not match the pinned sample.')

    def process(task):
        spec, events = task
        name = spec['repository']
        path = cache_path(clones, name)
        if events is None:
            events = extract_events(name, path, spec['refs'], globs)
        return summarise_repo(name, path, events)

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix('.partial')
    tasks = work()
    processed = 0
    with gzip.open(partial, 'wt', encoding='utf-8', compresslevel=4) as stream:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while chunk := list(itertools.islice(tasks, 3 * workers)):
                for rows in pool.map(process, chunk):
                    for row in rows:
                        stream.write(json.dumps(row, separators=(',', ':')) + '\n')
                    processed += 1
                    if processed % 100 == 0 or processed == len(records):
                        print(f'History features: {processed:,}/{len(records):,}', flush=True)
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description='Reconstruct Paper 3 lineages from pinned Git histories.')
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--clones', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--events', type=Path, help='Equivalent event archive from the same pinned sample.')
    args = parser.parse_args()
    collect(args.sample, args.clones, args.output, args.workers, args.events)


if __name__ == '__main__':
    main()
