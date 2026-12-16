# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.5.5",
#     "opencv-python-headless>=5.1.0.95",
# ]
# ///
r"""Review captured sessions before labelling: contact sheets, near-duplicates, integrity.

    uv run deploy/dataset/review_captures.py data/captures --out data/review
    uv run deploy/dataset/review_captures.py data/captures --out data/review \
        --sessions deploy/dataset/sessions.csv --excluded deploy/dataset/excluded.csv

With --sessions, each session's role and lighting come from that table (the
committed source of truth) instead of the capture manifests, and every role
must be one of: train, validation, test-seen, test-unseen.

With --excluded (the committed excluded.csv), excluded frames are left out of
the comparison, so the run shows what is still unresolved; every exclusion is
checked to name an existing frame with the same SHA-256 prefix; and, together
with --sessions, the frames per lighting and role are counted. A finished
cleaning ends with no CROSS-SPLIT pairs left.

Writes into --out (keep it out of git, e.g. under data/):

    contact_sheets/<block>__<session>.jpg
                        every frame of a session as a grid of thumbnails;
                        red border: proposed for exclusion, orange: in a
                        flagged pair but kept
    sessions_draft.csv  one row per session; the role comes from --sessions
                        if given, otherwise it is guessed from the capture note
    duplicates.csv      frame pairs that look like the same arrangement
    excluded_draft.csv  a proposal: which frame of each pair to exclude, and why

Nothing in the capture folders is changed. Review the drafts, then copy the
rows you agree with into the committed sessions.csv and excluded.csv.

Two similarity measures, both on grey, quarter-size, lightly blurred frames:

    changed   fraction of pixels differing by more than --level grey levels
              (the capture script's measure). Only meaningful within one
              lighting condition, since a lighting change alters every pixel.
    ncc       normalised cross-correlation: insensitive to overall brightness
              and contrast, so it also finds the same arrangement captured
              under two lighting conditions.

Pairs whose sessions have different roles are marked CROSS-SPLIT: that is
leakage and must be resolved. Pairs within one split only cost labelling
time. The console also prints the closest pairs across lighting conditions,
to show where --ncc-min sits relative to the data.

The script also checks every frame against the SHA-256 prefix in its
session's manifest (e.g. after a backup or copy), and reports frames missing
from the disk or from the manifest.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

RED = (40, 40, 220)       # BGR
ORANGE = (40, 160, 250)
WHITE = (255, 255, 255)
DARK = (30, 30, 30)

ROLES = ('train', 'validation', 'test-seen', 'test-unseen')


def small_gray(frame):
    """Grey image at a quarter of the size, lightly blurred (as at capture)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    small = cv2.resize(gray, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def changed_fraction(a, b, level):
    return float((cv2.absdiff(a, b) > level).mean())


def normalised(small):
    """Zero mean, unit length vector: dot products are correlations."""
    v = small.astype(np.float32).ravel()
    v -= v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def load_table(path):
    """Read sessions.csv: session name -> row; reject unknown roles."""
    with open(path, newline='') as f:
        table = {row['session'].strip(): row for row in csv.DictReader(f)}
    unknown = sorted({row['role'].strip() for row in table.values()} - set(ROLES))
    if unknown:
        raise SystemExit(f'{path}: unknown roles {unknown}; use one of {list(ROLES)}')
    return table


def load_sessions(root, table):
    """Every session folder below root that has a manifest.json.

    With a sessions table, role and lighting come from the table; without
    one, the role is guessed from the capture note and the lighting is the
    capture label.
    """
    sessions = []
    for manifest_path in sorted(root.glob('*/*/manifest.json')):
        folder = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        name = str(folder.relative_to(root))
        row = (table or {}).get(name)
        if table is not None and row is None:
            print(f'warning: {name} is not in the sessions table')
        sessions.append({
            'name': name,
            'folder': folder,
            'block': manifest.get('block', ''),
            'lighting': (row['lighting'].strip() if row and row.get('lighting', '').strip()
                         else manifest.get('lighting', '')),
            'note': manifest.get('note', ''),
            'role': row['role'].strip() if row else manifest.get('note', ''),
            'manifest': {f['file']: f for f in manifest.get('frames', [])},
        })
    if table is not None:
        for name in sorted(set(table) - {s['name'] for s in sessions}):
            print(f'warning: {name} is in the sessions table but not below {root}')
    return sessions


def load_excluded(path):
    """Read excluded.csv: (session, file) -> (sha256_16, reason)."""
    with open(path, newline='') as f:
        return {(row['session'].strip(), row['file'].strip()):
                (row['sha256_16'].strip(), row['reason'].strip())
                for row in csv.DictReader(f)}


def load_frames(sessions, excluded_list):
    """Read every frame not excluded; check it against its manifest entry."""
    frames, problems = [], []
    found = set()
    for s in sessions:
        on_disk = sorted(s['folder'].glob('scene_*.png'))
        names = {p.name for p in on_disk}
        for missing in sorted(set(s['manifest']) - names):
            problems.append(f'{s["name"]}/{missing}: in the manifest, not on disk '
                            '(fine if you deleted it)')
        for path in on_disk:
            data = path.read_bytes()
            key = (s['name'], path.name)
            if key in excluded_list:
                found.add(key)
                if hashlib.sha256(data).hexdigest()[:16] != excluded_list[key][0]:
                    problems.append(f'{s["name"]}/{path.name}: excluded, but its SHA-256 '
                                    'differs from the one in excluded.csv')
                continue
            entry = s['manifest'].get(path.name)
            if entry is None:
                problems.append(f'{s["name"]}/{path.name}: on disk, not in the manifest')
            elif hashlib.sha256(data).hexdigest()[:16] != entry['sha256_16']:
                problems.append(f'{s["name"]}/{path.name}: SHA-256 differs from the '
                                'manifest (file changed or damaged)')
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                problems.append(f'{s["name"]}/{path.name}: cannot be decoded')
                continue
            small = small_gray(image)
            frames.append({'session': s, 'file': path.name, 'path': path,
                           'image': image, 'small': small, 'vector': normalised(small),
                           'sha256_16': hashlib.sha256(data).hexdigest()[:16]})
    for session, file in sorted(set(excluded_list) - found):
        problems.append(f'excluded.csv names {session}/{file}, which does not exist')
    return frames, problems


def find_pairs(frames, level, changed_max, ncc_min):
    """Find flagged pairs, and sort the pairs across lighting conditions by similarity."""
    vectors = np.stack([f['vector'] for f in frames])
    ncc = vectors @ vectors.T
    flagged, cross_lighting = [], []
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            a, b = frames[i], frames[j]
            same_light = a['session']['lighting'] == b['session']['lighting']
            changed = (changed_fraction(a['small'], b['small'], level)
                       if same_light else None)
            pair = {'a': a, 'b': b, 'ncc': float(ncc[i, j]), 'changed': changed}
            if not same_light:
                cross_lighting.append(pair)
            if (changed is not None and changed <= changed_max) or pair['ncc'] >= ncc_min:
                pair['kind'] = ('CROSS-SPLIT' if a['session']['role'] != b['session']['role']
                                else 'same split')
                flagged.append(pair)
    cross_lighting.sort(key=lambda p: p['ncc'], reverse=True)
    return flagged, cross_lighting


def propose_exclusions(flagged):
    """Exclude one frame per pair, keeping the scarcer evaluation frames.

    Cross-split pairs: exclude the frame from the session with more frames
    (training sessions are the large ones). Same-split pairs: exclude the
    later frame. A frame already excluded settles its pairs.
    """
    excluded = {}
    order = sorted(flagged, key=lambda p: (p['kind'] != 'CROSS-SPLIT',
                                           p['changed'] if p['changed'] is not None
                                           else 1 - p['ncc']))
    for pair in order:
        a, b = pair['a'], pair['b']
        key_a = (a['session']['name'], a['file'])
        key_b = (b['session']['name'], b['file'])
        if key_a in excluded or key_b in excluded:
            pair['proposal'] = 'settled by another pair'
            continue
        if pair['kind'] == 'CROSS-SPLIT':
            size_a = len(a['session']['manifest'])
            size_b = len(b['session']['manifest'])
            drop, keep = (a, b) if size_a >= size_b else (b, a)
        else:
            drop, keep = b, a
        reason = (f'near-duplicate of {keep["session"]["name"]}/{keep["file"]} '
                  f'({pair["kind"]})')
        excluded[(drop['session']['name'], drop['file'])] = (drop, reason)
        pair['proposal'] = f'exclude {drop["session"]["name"]}/{drop["file"]}'
    return excluded


def contact_sheet(session, frames, excluded, in_pairs, thumb_width, columns):
    """All frames of one session as a labelled grid."""
    height, width = frames[0]['image'].shape[:2]
    thumb_height = round(thumb_width * height / width)
    pad, label_h, title_h = 8, 26, 44
    rows = -(-len(frames) // columns)
    sheet = np.full((title_h + rows * (thumb_height + label_h + pad) + pad,
                     columns * (thumb_width + pad) + pad, 3), 245, np.uint8)
    title = (f'{session["name"]}   block {session["block"]}   lighting '
             f'{session["lighting"]}   role {session["role"] or "?"}   '
             f'{len(frames)} frames')
    cv2.putText(sheet, title, (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, DARK, 2,
                cv2.LINE_AA)
    for index, frame in enumerate(frames):
        row, col = divmod(index, columns)
        x = pad + col * (thumb_width + pad)
        y = title_h + row * (thumb_height + label_h + pad)
        thumb = cv2.resize(frame['image'], (thumb_width, thumb_height),
                           interpolation=cv2.INTER_AREA)
        sheet[y:y + thumb_height, x:x + thumb_width] = thumb
        key = (session['name'], frame['file'])
        colour = RED if key in excluded else ORANGE if key in in_pairs else None
        if colour is not None:
            cv2.rectangle(sheet, (x - 3, y - 3), (x + thumb_width + 2, y + thumb_height + 2),
                          colour, 5)
        cv2.rectangle(sheet, (x, y + thumb_height), (x + thumb_width,
                      y + thumb_height + label_h), DARK, -1)
        cv2.putText(sheet, frame['file'], (x + 6, y + thumb_height + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return sheet


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('captures', help='root folder, e.g. data/captures')
    parser.add_argument('--out', required=True, help='folder for the review output')
    parser.add_argument('--sessions',
                        help='sessions.csv with columns session, role and lighting')
    parser.add_argument('--excluded', help='excluded.csv: leave these frames out')
    parser.add_argument('--level', type=int, default=12,
                        help='grey levels a pixel must change by to count as changed')
    parser.add_argument('--changed-max', type=float, default=0.02,
                        help='flag same-lighting pairs with at most this fraction changed')
    parser.add_argument('--ncc-min', type=float, default=0.97,
                        help='flag pairs with at least this correlation, any lighting')
    parser.add_argument('--thumb-width', type=int, default=410)
    parser.add_argument('--columns', type=int, default=4)
    args = parser.parse_args()

    root = Path(args.captures).expanduser()
    out = Path(args.out).expanduser()
    (out / 'contact_sheets').mkdir(parents=True, exist_ok=True)
    table = load_table(args.sessions) if args.sessions else None

    sessions = load_sessions(root, table)
    if not sessions:
        raise SystemExit(f'no session folders with a manifest.json below {root}')
    excluded_list = load_excluded(args.excluded) if args.excluded else {}
    frames, problems = load_frames(sessions, excluded_list)
    print(f'{len(sessions)} sessions, {len(frames)} frames'
          + (f' ({len(excluded_list)} excluded)' if excluded_list else ''))
    for problem in problems:
        print(f'  {problem}')

    flagged, cross_lighting = find_pairs(frames, args.level, args.changed_max, args.ncc_min)
    excluded = propose_exclusions(flagged)
    in_pairs = {(f['session']['name'], f['file'])
                for p in flagged for f in (p['a'], p['b'])}

    # --- write ------------------------------------------------------------
    for s in sessions:
        own = [f for f in frames if f['session'] is s]
        if own:
            sheet = contact_sheet(s, own, excluded, in_pairs, args.thumb_width, args.columns)
            name = f'{s["block"]}__{s["folder"].name}.jpg'
            cv2.imwrite(str(out / 'contact_sheets' / name), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])

    write_csv(out / 'sessions_draft.csv',
              ['session', 'block', 'lighting', 'role', 'note', 'frames_on_disk',
               'frames_in_manifest'],
              [[s['name'], s['block'], s['lighting'], s['role'], s['note'],
                sum(f['session'] is s for f in frames), len(s['manifest'])]
               for s in sessions])
    write_csv(out / 'duplicates.csv',
              ['frame_a', 'frame_b', 'role_a', 'role_b', 'lighting_a', 'lighting_b',
               'changed', 'ncc', 'kind', 'proposal'],
              [[f'{p["a"]["session"]["name"]}/{p["a"]["file"]}',
                f'{p["b"]["session"]["name"]}/{p["b"]["file"]}',
                p['a']['session']['role'], p['b']['session']['role'],
                p['a']['session']['lighting'], p['b']['session']['lighting'],
                '' if p['changed'] is None else round(p['changed'], 4),
                round(p['ncc'], 4), p['kind'], p.get('proposal', '')]
               for p in flagged])
    write_csv(out / 'excluded_draft.csv', ['session', 'file', 'sha256_16', 'reason'],
              [[name, file, frame['sha256_16'], reason]
               for (name, file), (frame, reason) in sorted(excluded.items())])

    # --- report -----------------------------------------------------------
    cross_split = sum(p['kind'] == 'CROSS-SPLIT' for p in flagged)
    print(f'\n{len(flagged)} flagged pairs ({cross_split} CROSS-SPLIT), '
          f'{len(excluded)} frames proposed for exclusion')
    for s in sessions:
        own = sum(f['session'] is s for f in frames)
        dropped = sum(name == s['name'] for name, _ in excluded)
        print(f'  {s["name"]:45s} role {s["role"] or "?":12s} {own:3d} frames'
              + (f', {dropped} proposed for exclusion, {own - dropped} left' if dropped else ''))
    if cross_lighting:
        print('\nclosest pairs across lighting conditions (flagged at ncc >= '
              f'{args.ncc_min}):')
        for p in cross_lighting[:5]:
            print(f'  ncc {p["ncc"]:.3f}  {p["a"]["session"]["name"]}/{p["a"]["file"]}'
                  f'  {p["b"]["session"]["name"]}/{p["b"]["file"]}')
    if table is not None:
        lightings = sorted({s['lighting'] for s in sessions})
        print(f'\nframes used, by lighting and role:\n  {"":22s}'
              + ''.join(f'{r:>12s}' for r in ROLES))
        for light in lightings + ['total']:
            counts = [sum(f['session']['role'] == r and light in ('total',
                          f['session']['lighting']) for f in frames) for r in ROLES]
            print(f'  {light:22s}' + ''.join(f'{c:12d}' for c in counts))
    print(f'\nwrote {out}/contact_sheets/, sessions_draft.csv, duplicates.csv, '
          'excluded_draft.csv')


if __name__ == '__main__':
    main()
