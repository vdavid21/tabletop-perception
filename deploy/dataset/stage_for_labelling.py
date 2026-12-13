# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
r"""Copy the frames to label into one folder per role, named so labels map back.

    uv run deploy/dataset/stage_for_labelling.py data/captures --out data/labelling \
        --sessions deploy/dataset/sessions.csv --excluded deploy/dataset/excluded.csv

Writes a new folder --out (keep it out of git). It must not exist yet, and it
is only created if every check passed:

    <role>/<block>__<session>__<frame>.png

for the roles train, validation, test-seen and test-unseen. The file name
says where the frame comes from, so coco_to_masks.py maps a label export back
without a table. The role is only the folder: if a session's role changes in
sessions.csv, no label has to change.

The copies are byte-identical to the captures; every frame is checked against
the SHA-256 prefix in its session manifest. Labelling tools may write their
own files next to the images (X-AnyLabeling saves a .json per image), which
then happens in the copy and never in data/captures.

Checks (if any fails, nothing is written):

    - every session in sessions.csv has a folder with a manifest.json
    - every frame in a manifest exists on disk
    - every scene_*.png on disk is in its manifest, with the same SHA-256 prefix
    - every row of excluded.csv names an existing frame with that SHA-256 prefix

Session folders that are not in sessions.csv are reported and left out.

Prints the frames per lighting and role; they must match the table that
review_captures.py prints for the same sessions.csv and excluded.csv.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROLES = ('train', 'validation', 'test-seen', 'test-unseen')


def load_sessions(path):
    """Read sessions.csv: session name -> (role, lighting); reject unknown roles."""
    with open(path, newline='') as f:
        table = {row['session'].strip(): (row['role'].strip(), row['lighting'].strip())
                 for row in csv.DictReader(f)}
    unknown = sorted({role for role, _ in table.values()} - set(ROLES))
    if unknown:
        raise SystemExit(f'{path}: unknown roles {unknown}; use one of {list(ROLES)}')
    return table


def load_excluded(path):
    """Read excluded.csv: (session, file) -> SHA-256 prefix."""
    with open(path, newline='') as f:
        return {(row['session'].strip(), row['file'].strip()): row['sha256_16'].strip()
                for row in csv.DictReader(f)}


def stage(captures, sessions, excluded, work):
    """Copy every frame that is not excluded into work/; return (counts, errors)."""
    errors = []
    counts = {}  # (lighting, role) -> frames
    on_disk = {str(p.parent.relative_to(captures))
               for p in captures.glob('*/*/manifest.json')}
    for name in sorted(on_disk - set(sessions)):
        print(f'warning: {name} is not in sessions.csv, left out')
    found = set()
    for name, (role, lighting) in sessions.items():
        counts.setdefault((lighting, role), 0)
        folder = captures / name
        if name not in on_disk:
            errors.append(f'{name}: no session folder with a manifest.json below {captures}')
            continue
        manifest = json.loads((folder / 'manifest.json').read_text())
        entries = {f['file']: f for f in manifest.get('frames', [])}
        files = sorted(p.name for p in folder.glob('scene_*.png'))
        for missing in sorted(set(entries) - set(files)):
            errors.append(f'{name}/{missing}: in the manifest, not on disk')
        block, session = name.split('/')
        for file in files:
            data = (folder / file).read_bytes()
            sha = hashlib.sha256(data).hexdigest()[:16]
            if (name, file) in excluded:
                found.add((name, file))
                if sha != excluded[(name, file)]:
                    errors.append(f'{name}/{file}: excluded, but its SHA-256 differs from '
                                  'the one in excluded.csv')
                continue
            if file not in entries:
                errors.append(f'{name}/{file}: on disk, not in the manifest')
                continue
            if sha != entries[file]['sha256_16']:
                errors.append(f'{name}/{file}: SHA-256 differs from the manifest '
                              '(file changed or damaged)')
                continue
            target = work / role / f'{block}__{session}__{file}'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            counts[(lighting, role)] += 1
    for name, file in sorted(set(excluded) - found):
        errors.append(f'excluded.csv names {name}/{file}, which does not exist')
    return counts, errors


def print_counts(counts):
    lightings = list(dict.fromkeys(lighting for lighting, _ in counts))
    width = max(len(lighting) for lighting in [*lightings, 'total'])
    print(f'\n{"":<{width}}' + ''.join(f'{role:>13}' for role in ROLES) + f'{"total":>8}')
    for lighting in [*lightings, 'total']:
        row = [sum(n for (li, ro), n in counts.items()
                   if ro == role and lighting in (li, 'total')) for role in ROLES]
        print(f'{lighting:<{width}}' + ''.join(f'{n:>13}' for n in row) + f'{sum(row):>8}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('captures', help='root of the capture sessions, e.g. data/captures')
    parser.add_argument('--out', required=True, help='new folder for the copies')
    parser.add_argument('--sessions', required=True, help='sessions.csv')
    parser.add_argument('--excluded', required=True, help='excluded.csv')
    args = parser.parse_args()

    captures = Path(args.captures).expanduser()
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f'{out} exists; stage into a new folder')
    sessions = load_sessions(args.sessions)
    excluded = load_excluded(args.excluded)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'{out.name}.', dir=out.parent))
    try:
        counts, errors = stage(captures, sessions, excluded, work)
        if not errors:
            work.rename(out)
    finally:
        if work.exists():  # an error or an interruption: leave nothing half-written
            shutil.rmtree(work)
    print_counts(counts)
    if errors:
        print(f'\n{len(errors)} error(s), nothing written:')
        for error in errors:
            print(f'    {error}')
        raise SystemExit(1)
    print(f'\n{sum(counts.values())} frames staged in {out}')


if __name__ == '__main__':
    main()
