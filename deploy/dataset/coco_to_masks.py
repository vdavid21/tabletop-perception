# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.5.5",
#     "opencv-python-headless>=5.1.0.95",
# ]
# ///
r"""Convert a COCO instance export into class-id masks, with checks and overlays.

    uv run deploy/dataset/coco_to_masks.py export/annotations/instances_default.json \
        --out data/labels/<run> --sessions deploy/dataset/sessions.csv \
        --captures data/captures --excluded deploy/dataset/excluded.csv --overlays

Every image in the export must name its capture frame, in one of two ways:

    file name  <block>__<session>__<frame>.png, as stage_for_labelling.py
               names the copies (and as in the contact sheets), e.g.
               train__20261211_222319_room_light__scene_0002.png
    --names    a CSV with columns file_name, session, file, where session is
               written as in sessions.csv (train/20261211_222319_room_light)

Class ids are taken from the label names, never from the export's category
ids (those depend on the order in which the labels were created):

    0 background (every unlabelled pixel)
    1 cup   2 coin   3 spoon   4 fork   5 knife
    255 ignore

Writes a new folder --out (keep it out of git, e.g. under data/). It must not
exist yet, and it is only created if every frame converted without error, so
a folder of masks is always complete and never mixed with an older run:

    masks/<role>/<block>__<session>__<frame>.png
                    single-channel uint8 PNG of class ids, with the same role
                    folder and file name as the image that
                    stage_for_labelling.py staged, so image and mask pair up
    overlays/<role>/<block>__<session>__<frame>.jpg
                    with --overlays: the labels drawn over the frame,
                    numbered by annotation id

The role comes from --sessions (sessions.csv), never from the export.

Checks, reported per frame:

    frame      with --captures: the frame exists, matches the SHA-256 prefix
               in its session's manifest, and has the size given in the export
    excluded   with --excluded: a labelled frame that is excluded is skipped
    labels     an unknown label name is an error
    empty      a frame without any object is written as all background, so
               make sure it was really labelled and not just left untouched
    overlap    labels follow visible pixels only, so instances should not
               overlap. Pixels claimed by two different classes become 255
               (ignore) and are listed, to be fixed in the labelling tool.
               Overlap with an 'ignore' region is intended and not listed.
    duplicate  two instances of one class with IoU >= --duplicate-iou: the
               same object labelled twice
    island     a separate part of an instance smaller than --min-island
               pixels: usually a speck left over by the model, but it can be
               a real piece of an occluded object, so it is only reported

Masks are read as RLE (uncompressed or compressed) or as polygons. CVAT
writes every mask as uncompressed RLE with iscrowd=1. In COCO evaluation
tools iscrowd=1 means "a crowd region, do not evaluate", so a standard loader
would silently drop all of them; this script ignores the flag.

Polygons are filled by pixel centre, which matches pycocotools except for a
few boundary pixels. A COCO polygon cannot describe a hole: the opening of a
cup handle needs a mask, or it is filled as cup.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

CLASS_IDS = {'cup': 1, 'coin': 2, 'spoon': 3, 'fork': 4, 'knife': 5, 'ignore': 255}
IGNORE = 255
ROLES = ('train', 'validation', 'test-seen', 'test-unseen')
CLASS_NAMES = {cid: name for name, cid in CLASS_IDS.items()}
COLOURS = {  # BGR; the label colours of the CVAT project
    1: (51, 153, 204),
    2: (55, 250, 250),
    3: (250, 183, 50),
    4: (209, 240, 170),
    5: (55, 96, 255),
    IGNORE: (152, 137, 137),
}


def rle_counts_from_string(text):
    """Run lengths from COCO's compressed RLE string (the pycocotools format)."""
    counts = []
    pos = 0
    while pos < len(text):
        value, shift, more = 0, 0, True
        while more:
            char = ord(text[pos]) - 48
            value |= (char & 0x1f) << shift
            more = bool(char & 0x20)
            pos += 1
            shift += 5
            if not more and char & 0x10:
                value |= -1 << shift
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def decode_rle(segmentation, height, width):
    counts = segmentation['counts']
    if isinstance(counts, str):
        counts = rle_counts_from_string(counts)
    if list(segmentation['size']) != [height, width]:
        raise ValueError(f'RLE size {segmentation["size"]} is not {[height, width]}')
    runs = np.asarray(counts, dtype=np.int64)
    if runs.sum() != height * width:
        raise ValueError(f'RLE covers {runs.sum()} pixels, not {height * width}')
    values = np.zeros(len(runs), np.uint8)
    values[1::2] = 1  # runs alternate, starting with background
    # COCO RLE runs down the columns (column-major order).
    return np.repeat(values, runs).reshape(width, height).T.copy()


def rasterise_polygons(polygons, height, width):
    """Pixels whose centre lies inside any of the polygons.

    COCO coordinates put the corner of the first pixel at (0, 0), so pixel
    (x, y) has its centre at (x + 0.5, y + 0.5). cv2.fillPoly would also fill
    every pixel the outline touches, which makes each object about half a
    pixel larger all round (3-4 % of a coin's area).
    """
    mask = np.zeros((height, width), np.uint8)
    for polygon in polygons:
        xy = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        x_lo, y_lo = np.maximum(np.floor(xy.min(axis=0)).astype(int), 0)
        x_hi = min(int(np.ceil(xy[:, 0].max())) + 1, width)
        y_hi = min(int(np.ceil(xy[:, 1].max())) + 1, height)
        if x_hi <= x_lo or y_hi <= y_lo:
            continue
        px = np.arange(x_lo, x_hi) + 0.5
        py = (np.arange(y_lo, y_hi) + 0.5)[:, None]
        inside = np.zeros((y_hi - y_lo, x_hi - x_lo), bool)
        x0, y0 = xy[:, 0], xy[:, 1]
        for ax, ay, bx, by in zip(x0, y0, np.roll(x0, -1), np.roll(y0, -1)):
            if ay == by:
                continue
            crosses = (ay > py) != (by > py)  # rows whose centre line this edge crosses
            x_cross = ax + (py - ay) * (bx - ax) / (by - ay)
            inside ^= crosses & (px < x_cross)  # even-odd rule
        mask[y_lo:y_hi, x_lo:x_hi] |= inside.astype(np.uint8)
    return mask


def decode_mask(segmentation, height, width):
    if isinstance(segmentation, dict):
        return decode_rle(segmentation, height, width)
    return rasterise_polygons(segmentation, height, width)


def load_names(path):
    """Read the --names CSV: export file name -> (session, frame file)."""
    with open(path, newline='') as f:
        return {row['file_name']: (row['session'].strip(), row['file'].strip())
                for row in csv.DictReader(f)}


def load_sessions(path):
    """Read sessions.csv: session name -> role; reject unknown roles."""
    with open(path, newline='') as f:
        table = {row['session'].strip(): row['role'].strip() for row in csv.DictReader(f)}
    unknown = sorted(set(table.values()) - set(ROLES))
    if unknown:
        raise SystemExit(f'{path}: unknown roles {unknown}; use one of {list(ROLES)}')
    return table


def load_excluded(path):
    """Read excluded.csv: (session, file) -> reason."""
    with open(path, newline='') as f:
        return {(row['session'].strip(), row['file'].strip()): row['reason'].strip()
                for row in csv.DictReader(f)}


def frame_of(file_name, names):
    """(session, frame file) for an export image, or raise ValueError."""
    if names is not None:
        if file_name not in names:
            raise ValueError('not in the --names table')
        return names[file_name]
    parts = Path(file_name).name.split('__')
    if len(parts) != 3:
        raise ValueError('name is not <block>__<session>__<frame>.png; use --names')
    block, session, frame = parts
    return f'{block}/{session}', frame


def read_frame(captures, session, frame, manifests):
    """Read a capture frame and check it against its manifest; raise ValueError."""
    folder = captures / session
    if session not in manifests:
        manifest_path = folder / 'manifest.json'
        if not manifest_path.exists():
            raise ValueError(f'no manifest.json in {folder}')
        manifest = json.loads(manifest_path.read_text())
        manifests[session] = {f['file']: f for f in manifest.get('frames', [])}
    path = folder / frame
    if not path.exists():
        raise ValueError(f'{path} does not exist')
    data = path.read_bytes()
    entry = manifests[session].get(frame)
    if entry is None:
        raise ValueError(f'{frame} is not in the manifest of {session}')
    if hashlib.sha256(data).hexdigest()[:16] != entry['sha256_16']:
        raise ValueError(f'{path} does not match its manifest (file changed or damaged)')
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def class_map(instances, height, width):
    """Combine the instance masks of one frame into a class-id mask."""
    unions = {}
    for inst in instances:
        cid = inst['class_id']
        unions.setdefault(cid, np.zeros((height, width), np.uint8))
        unions[cid] |= inst['mask']
    result = np.zeros((height, width), np.uint8)
    claims = np.zeros((height, width), np.uint8)  # number of classes per pixel
    for cid, union in unions.items():
        if cid != IGNORE:
            result[union > 0] = cid
            claims += union
    result[claims > 1] = IGNORE
    if IGNORE in unions:
        result[unions[IGNORE] > 0] = IGNORE
    return result


def check_instances(instances, duplicate_iou, min_island):
    """Overlap, duplicate and island messages for the instances of one frame."""
    messages = []
    objects = [inst for inst in instances if inst['class_id'] != IGNORE]
    for i, a in enumerate(objects):
        for b in objects[i + 1:]:
            inter = int(np.count_nonzero(a['mask'] & b['mask']))
            if not inter:
                continue
            pair = f'#{a["id"]} {a["name"]} and #{b["id"]} {b["name"]}'
            if a['class_id'] != b['class_id']:
                messages.append(f'overlap: {pair} share {inter} px (set to ignore)')
            else:
                iou = inter / int(np.count_nonzero(a['mask'] | b['mask']))
                if iou >= duplicate_iou:
                    messages.append(f'duplicate: {pair}, IoU {iou:.3f}')
    for inst in instances:
        count, _, stats, _ = cv2.connectedComponentsWithStats(inst['mask'], connectivity=8)
        areas = sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
        small = [a for a in areas[1:] if a < min_island]
        if small:
            messages.append(f'island: #{inst["id"]} {inst["name"]} has {len(small)} '
                            f'part(s) under {min_island} px, sizes {small}')
    return messages


def draw_overlay(image, classes, instances):
    colour = np.zeros_like(image)
    for cid, bgr in COLOURS.items():
        colour[classes == cid] = bgr
    blend = cv2.addWeighted(image, 0.6, colour, 0.4, 0)
    out = image.copy()
    labelled = classes > 0
    out[labelled] = blend[labelled]
    for inst in instances:
        contours, _ = cv2.findContours(inst['mask'], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, COLOURS[inst['class_id']], 1)
    for inst in instances:
        ys, xs = np.nonzero(inst['mask'])
        if len(xs):
            org = (int(xs.min()), max(int(ys.min()) - 4, 12))
            text = f'#{inst["id"]} {inst["name"]}'
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
    return out


def convert(coco, args, work):
    """Convert every image of the export into work/; return the list of errors."""
    captures = Path(args.captures).expanduser() if args.captures else None
    sessions = load_sessions(args.sessions)
    names = load_names(args.names) if args.names else None
    excluded = load_excluded(args.excluded) if args.excluded else {}
    categories = {c['id']: c['name'] for c in coco['categories']}
    unknown = sorted(set(categories.values()) - set(CLASS_IDS))
    if unknown:
        return [f'unknown label names {unknown}; expected {sorted(CLASS_IDS)}']
    by_image = {}
    for ann in coco['annotations']:
        by_image.setdefault(ann['image_id'], []).append(ann)

    errors, warnings = [], 0
    seen = {}
    manifests = {}
    instance_counts = dict.fromkeys(CLASS_IDS, 0)
    pixel_counts = np.zeros(256, np.int64)
    converted = 0
    per_role = {}
    for image in sorted(coco['images'], key=lambda im: im['file_name']):
        label = image['file_name']
        height, width = image['height'], image['width']
        try:
            session, frame = frame_of(label, names)
        except ValueError as e:
            errors.append(f'{label}: {e}')
            continue
        key = f'{session}/{frame}'
        if session not in sessions:
            errors.append(f'{key} ({label}): session is not in sessions.csv')
            continue
        role = sessions[session]
        if key in seen:
            errors.append(f'{label}: same frame as {seen[key]} ({key}), labelled twice')
            continue
        seen[key] = label
        if (session, frame) in excluded:
            print(f'{key}: excluded ({excluded[(session, frame)]}), skipped')
            warnings += 1
            continue
        picture = None
        if captures is not None:
            try:
                picture = read_frame(captures, session, frame, manifests)
            except ValueError as e:
                errors.append(f'{key}: {e}')
                continue
            if picture.shape[:2] != (height, width):
                errors.append(f'{key}: frame is {picture.shape[1]}x{picture.shape[0]}, '
                              f'export says {width}x{height}')
                continue
        instances = []
        try:
            for ann in sorted(by_image.get(image['id'], []), key=lambda a: a['id']):
                name = categories[ann['category_id']]
                instances.append({
                    'id': ann['id'], 'name': name, 'class_id': CLASS_IDS[name],
                    'mask': decode_mask(ann['segmentation'], height, width),
                })
        except ValueError as e:
            errors.append(f'{key}: {e}')
            continue

        classes = class_map(instances, height, width)
        messages = check_instances(instances, args.duplicate_iou, args.min_island)
        if not instances:
            messages.append('empty: no objects, written as all background')
        summary = ', '.join(f'{sum(i["name"] == n for i in instances)} {n}'
                            for n in CLASS_IDS if any(i['name'] == n for i in instances))
        print(f'{key} ({label}): {summary or "no objects"}')
        for message in messages:
            print(f'    {message}')
        warnings += len(messages)

        stem = f'{session.replace("/", "__")}__{Path(frame).stem}'
        mask_path = work / 'masks' / role / f'{stem}.png'
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mask_path), classes)
        if args.overlays:
            overlay_path = work / 'overlays' / role / f'{stem}.jpg'
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay_path), draw_overlay(picture, classes, instances),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        per_role[role] = per_role.get(role, 0) + 1
        for inst in instances:
            instance_counts[inst['name']] += 1
        pixel_counts += np.bincount(classes.ravel(), minlength=256)
        converted += 1

    roles = ', '.join(f'{per_role[r]} {r}' for r in ROLES if r in per_role)
    print(f'\n{converted} frames converted ({roles or "none"}), {warnings} warning(s)')
    total = pixel_counts.sum()
    if total:
        print(f'{"class":<12}{"instances":>10}{"pixels":>12}{"share":>8}')
        for cid in (0, *sorted(CLASS_NAMES)):
            name = 'background' if cid == 0 else CLASS_NAMES[cid]
            count = '' if cid == 0 else instance_counts[name]
            print(f'{name:<12}{count:>10}{pixel_counts[cid]:>12}'
                  f'{100 * pixel_counts[cid] / total:>7.2f}%')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('coco', help='COCO json, e.g. annotations/instances_default.json')
    parser.add_argument('--out', required=True,
                        help='new folder for masks and overlays (must not exist)')
    parser.add_argument('--sessions', required=True,
                        help='sessions.csv: the role of each session')
    parser.add_argument('--captures',
                        help='root of the capture sessions, e.g. data/captures; checks '
                             'every frame against its manifest (needed for --overlays)')
    parser.add_argument('--names', help='CSV mapping export file names to frames')
    parser.add_argument('--excluded', help='excluded.csv: skip these frames')
    parser.add_argument('--overlays', action='store_true',
                        help='also draw the labels over each frame')
    parser.add_argument('--duplicate-iou', type=float, default=0.5,
                        help='same-class instances overlapping this much are reported')
    parser.add_argument('--min-island', type=int, default=50,
                        help='report separate parts of an instance smaller than this')
    args = parser.parse_args()
    if args.overlays and not args.captures:
        parser.error('--overlays needs --captures')

    coco = json.loads(Path(args.coco).read_text())
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f'{out} exists; write each run into a new folder')
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'{out.name}.', dir=out.parent))
    try:
        errors = convert(coco, args, work)
        if not errors:
            work.rename(out)
            print(f'written to {out}')
    finally:
        if work.exists():  # an error or an interruption: leave nothing half-written
            shutil.rmtree(work)
    if errors:
        print(f'\n{len(errors)} error(s), nothing written:')
        for error in errors:
            print(f'    {error}')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
