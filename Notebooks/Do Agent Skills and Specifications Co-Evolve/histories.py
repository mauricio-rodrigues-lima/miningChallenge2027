import argparse
import hashlib
import re
import subprocess
from array import array
from concurrent.futures import ThreadPoolExecutor
from fnmatch import translate
from pathlib import Path

import numpy as np

from inputs import GIT_ENV, cache_path, load_sample


RULE_VERSION = 'path-scopes-v1'
CORE_SKILL, CORE_SPEC, BROAD_SKILL, BROAD_SPEC = 1, 2, 4, 8
CORE_SPEC_NAMES = {b'spec.md', b'specs.md'}
SPEC_FOLDERS = re.compile(rb'(?:^|/)(?:spec|specs|specification|specifications|openspec|\.specify)(?:/)')
SKILL_RULES = [
    'agents.md', '*/agents.md', 'claude.md', '*/claude.md', 'gemini.md', '*/gemini.md',
    'codex.md', '*/codex.md', 'copilot-instructions.md', '*/copilot-instructions.md',
    '*.instructions.md', '.cursorrules', '*/.cursorrules', '.windsurfrules', '*/.windsurfrules',
    '.clinerules', '*/.clinerules', '.clinerules/*', '*/.clinerules/*',
    '.cursor/rules/*', '*/.cursor/rules/*', '.roo/rules/*', '*/.roo/rules/*',
    '.github/instructions/*', '*/.github/instructions/*', 'skills/*', '*/skills/*',
]
SKILL_PATTERN = re.compile('|'.join(map(translate, SKILL_RULES)).encode('ascii'))


def classify(path):
    path = path.lower()
    name = path.rsplit(b'/', 1)[-1]
    if name == b'skill.md':
        return CORE_SKILL | BROAD_SKILL
    if name in CORE_SPEC_NAMES:
        return CORE_SPEC | BROAD_SPEC
    if name.endswith(b'.md') and (SPEC_FOLDERS.search(path)
                                or (b'/.kiro/' in b'/' + path
                                    and name in {b'requirements.md', b'design.md', b'tasks.md'})):
        return BROAD_SPEC
    return BROAD_SKILL if SKILL_PATTERN.fullmatch(path) else 0


def fields(stream):
    rest = b''
    while block := stream.read(256 * 1024):
        *values, rest = (rest + block).split(b'\0')
        yield from values
    if rest:
        raise ValueError('Incomplete NUL-terminated Git output.')


def extract(path, tips):
    timestamps = array('q')
    masks = bytearray()
    command = [
        'git', '--no-replace-objects', '-C', str(path), 'log',
        '--format=%x00%x01%H%x00%at%x00', '--name-status', '-z', '--root',
        '--diff-merges=off', '--find-renames=50%', '-l1000',
        '--no-show-signature', '--no-notes', '--no-ext-diff', '--no-textconv',
        '--stdin', '--',
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=GIT_ENV) as process:
        try:
            process.stdin.write(('\n'.join(tips) + '\n').encode('ascii'))
            process.stdin.close()
            tokens = fields(process.stdout)
            for token in tokens:
                code = token.lstrip(b'\n')
                if code.startswith(b'\x01'):
                    timestamps.append(int(next(tokens)))
                    masks.append(0)
                elif code:
                    operation = code[:1]
                    if not masks or operation not in b'ACDMRTUXB':
                        raise ValueError(f'Unexpected Git status in {path.name}.')
                    first = next(tokens)
                    second = next(tokens) if operation in (b'R', b'C') else b''
                    if operation in (b'A', b'M', b'R', b'D'):
                        masks[-1] |= classify(first) | (classify(second) if second else 0)
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise RuntimeError(f'Git history extraction failed: {path.name}')
    if not timestamps:
        raise ValueError(f'No commits at the pinned tips: {path.name}')
    return np.asarray(timestamps, dtype=np.int64), np.frombuffer(masks, dtype=np.uint8)


def collect(sample_path, clones, output, workers):
    sample = load_sample(sample_path)
    records = sample['repositories']
    checkpoints = output.parent / 'calendar-cache'
    checkpoints.mkdir(parents=True, exist_ok=True)

    def run(record):
        path = cache_path(clones, record['repository'])
        digest = hashlib.sha256((RULE_VERSION + '\n' + '\n'.join(record['refs'])).encode()).hexdigest()[:16]
        saved = checkpoints / f'{path.stem}-{digest}.npz'
        if saved.is_file():
            with np.load(saved, allow_pickle=False) as data:
                return data['times'], data['flags'], int(data['coverage'])
        if not path.is_dir():
            raise FileNotFoundError(f"Restore the pinned history first: {record['repository']}")
        times, masks = extract(path, record['refs'])
        coverage = int(np.bitwise_or.reduce(masks))
        if coverage & (BROAD_SKILL | BROAD_SPEC) != (BROAD_SKILL | BROAD_SPEC):
            times, masks = times[:0], masks[:0]
        partial = saved.with_suffix('.partial')
        with partial.open('wb') as stream:
            np.savez_compressed(stream, times=times, flags=masks, coverage=coverage)
        partial.replace(saved)
        return times, masks, coverage

    repositories, parts, flags, offsets, coverage = [], [], [], [0], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (record, (times, masks, scope)) in enumerate(zip(records, pool.map(run, records)), 1):
            repositories.append(record['repository'])
            coverage.append(scope)
            if times.size:
                parts.append(times)
                flags.append(masks)
            offsets.append(offsets[-1] + times.size)
            if index % 100 == 0 or index == len(records):
                print(f'Git histories extracted: {index:,}/{len(records):,}', flush=True)
    if not parts:
        raise ValueError('No paired calendars in the historical sample.')
    partial = output.with_suffix('.partial')
    with partial.open('wb') as stream:
        np.savez_compressed(stream, repositories=repositories, offsets=offsets, coverage=coverage,
                            times=np.concatenate(parts), flags=np.concatenate(flags), workers=workers,
                            git=subprocess.check_output(['git', '--version'], text=True).strip())
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description='Extract Paper 2 commit calendars and artifact flags.')
    parser.add_argument('--sample', required=True, type=Path)
    parser.add_argument('--clones', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=12, type=int)
    args = parser.parse_args()
    collect(args.sample, args.clones, args.output, args.workers)


if __name__ == '__main__':
    main()
