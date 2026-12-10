"""Read-only integration of full-document extraction and auxiliary supervision."""
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from .normalization import compact, strict_loads
from .training import build_messages

PRIMARY = ('part1_schema_guided', 'part2_schema_induction')
AUXILIARY = ('text_recognition', 'text_grounding', 'layout_grounding',
             'relevance_classification', 'occlusion_detection')
TASKS = PRIMARY + AUXILIARY
SPLITS = ('train', 'val', 'test')
TASK_WEIGHTS = dict(zip(TASKS, (28, 42, 10, 8, 6, 3, 3)))


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield strict_loads(line)
                except ValueError as e:
                    raise ValueError(f'{path}:{i}: {e}') from e


def stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def matches_schema(schema, value):
    if isinstance(schema, dict):
        return (isinstance(value, dict) and schema.keys() == value.keys()
                and all(matches_schema(s, value[k]) for k, s in schema.items()))
    if isinstance(schema, list):
        return (len(schema) == 1 and isinstance(value, list)
                and all(matches_schema(schema[0], v) for v in value))
    if schema == 'string | null':
        return value is None or isinstance(value, str)
    if schema == 'boolean':
        return type(value) is bool
    return False


def extraction_value(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and k and extraction_value(v)
                   for k, v in value.items())
    if isinstance(value, list):
        return all(isinstance(v, dict) and extraction_value(v) for v in value)
    return value is None or isinstance(value, str)


def is_box(box):
    return (isinstance(box, list) and len(box) == 4
            and all(type(x) is int and 0 <= x <= 1000 for x in box)
            and box[0] < box[2] and box[1] < box[3])


def boxes_valid(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'bbox' or k.endswith('_bbox'):
                if not is_box(v): return False
            elif k.endswith('_bboxes'):
                if not isinstance(v, list) or not all(is_box(b) for b in v):
                    return False
            elif not boxes_valid(v): return False
    elif isinstance(obj, list):
        return all(boxes_valid(v) for v in obj)
    return True


def validate_annotation(a):
    if set(a) != {'id', 'task', 'schema', 'ground_truth'}:
        raise ValueError('Unexpected annotation keys')
    t, s, g = a['task'], a['schema'], a['ground_truth']
    if type(a['id']) is not int or t not in TASKS or not isinstance(g, dict):
        raise ValueError('Invalid annotation identity or target')
    if t == PRIMARY[0]:
        valid = isinstance(s, dict) and matches_schema(s, g)
    elif t == PRIMARY[1]:
        valid = s is None and extraction_value(g)
    else:
        valid = isinstance(s, dict) and boxes_valid(s) and boxes_valid(g)
        if not valid: raise ValueError(f'Invalid spatial request: {t}')
        if t == 'text_recognition':
            valid = is_box(s.get('bbox')) and isinstance(g.get('text'), str) and bool(g['text'].strip())
        elif t == 'text_grounding':
            valid = is_box(g.get('bbox')) and ((s.get('mode') == 'one_visible_occurrence' and bool(s.get('text'))) or (s.get('mode') == 'semantic_value' and bool(s.get('concept'))))
        elif t == 'relevance_classification':
            valid = is_box(s.get('bbox')) and g.get('relevance') in ('relevant', 'irrelevant')
        elif t == 'occlusion_detection':
            valid = is_box(s.get('bbox')) and g.get('visibility') in ('readable', 'empty', 'partially_occluded', 'fully_occluded', 'unreadable')
        else:
            rel = s.get('relation')
            if rel == 'label_value':
                valid = is_box(s.get('label_bbox')) and is_box(g.get('value_bbox'))
            elif rel == 'same_row':
                cells = g.get('cells', [])
                valid = (is_box(s.get('anchor_bbox')) and bool(cells)
                         and all(is_box(c.get('bbox')) and c.get('concept') in s.get('requested_concepts', []) for c in cells))
            else:
                key = {'same_column': 'cell_bboxes', 'section_membership': 'member_bboxes',
                       'table_membership': 'member_bboxes', 'multiline_value': 'line_bboxes',
                       'reading_order': 'ordered_bboxes'}.get(rel)
                candidates = s.get('candidate_bboxes', [])
                allowed = candidates + ([s.get('anchor_bbox')] if rel == 'multiline_value' else [])
                valid = (key is not None and bool(g.get(key)) and bool(candidates)
                         and all(b in allowed for b in g[key]))
                if rel == 'reading_order':
                    valid = valid and Counter(map(tuple, g[key])) == Counter(map(tuple, candidates))
                elif rel == 'multiline_value':
                    valid = valid and is_box(s.get('anchor_bbox')) and s['anchor_bbox'] in g[key]
                else:
                    valid = valid and is_box(s.get('heading_bbox'))
    if not valid:
        raise ValueError(f'Invalid schema/target: {t}')


def source_files(data):
    data = Path(data)
    mc = data / 'MC-OCR'
    return {'synthetic': data / 'synthetic/annotations.jsonl',
            'mcocr_train': mc / 'adapted/train/annotations.jsonl',
            'mcocr_val': mc / 'adapted/val/annotations.jsonl',
            'grounding_train': mc / 'grounding/train/annotations.jsonl',
            'grounding_val': mc / 'grounding/val/annotations.jsonl'}


def load_sources(data):
    """Merge annotations using resolved paths; never use evidence images as inputs."""
    data = Path(data).resolve()
    sources = source_files(data)
    manifest = data / 'synthetic/metadata/manifest.jsonl'
    groups = {}
    for row in read_jsonl(manifest):
        image_id, base = str(row['image_id']), str(row['base_doc_id'])
        if image_id in groups and groups[image_id] != base:
            raise ValueError(f'Conflicting base_doc_id: {image_id}')
        groups[image_id] = base
    records, inventory = {}, {}
    duplicate_annotations = 0
    for source, path in sources.items():
        if source.startswith('grounding_'):
            owner = 'mcocr_' + source.split('_')[-1]
            image_dir = sources[owner].parent / 'images'
            expected_tasks = AUXILIARY
        else:
            owner = source
            image_dir = path.parent / 'images'
            expected_tasks = TASKS if source == 'synthetic' else PRIMARY
        image_dir = image_dir.resolve()
        seen, counts = set(), Counter()
        for row in read_jsonl(path):
            if set(row) != {'image', 'annotations'} or not isinstance(row['annotations'], list):
                raise ValueError(f'Invalid image record in {path}')
            raw = Path(row['image'].replace('\\', '/'))
            if raw.is_absolute() or ':' in str(raw):
                raise ValueError(f'Expected relative path: {raw}')
            image = (path.parent / raw).resolve()
            if image.parent != image_dir or not image.is_relative_to(data):
                raise ValueError(f'Not a permitted full-document image: {image}')
            key = image.relative_to(data).as_posix()
            if key in seen: raise ValueError(f'Duplicate source image: {key}')
            seen.add(key)
            if not row['annotations']: raise ValueError(f'Empty image record: {key}')
            if [a['id'] for a in row['annotations']] != list(range(1, len(row['annotations']) + 1)):
                raise ValueError(f'Non-sequential annotation IDs: {key}')
            if source.startswith('grounding_'):
                if key not in records or records[key]['source'] != owner:
                    raise ValueError(f'Grounding has no corresponding extraction image: {key}')
            else:
                if key in records: raise ValueError(f'Repeated image identity: {key}')
                if owner == 'synthetic' and image.stem not in groups:
                    raise ValueError(f'Missing synthetic group: {key}')
                group = 'synthetic:' + groups[image.stem] if owner == 'synthetic' else 'mcocr:' + image.stem
                records[key] = {'image': key, 'source': owner, 'group': group, 'annotations': []}
            target = records[key]['annotations']
            existing = {(a['task'], stable(a['schema'])): stable(a['ground_truth']) for a in target}
            for a in row['annotations']:
                try:
                    validate_annotation(a)
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    raise ValueError(f'{path}: {key}, annotation {a.get("id")}: {e}') from e
                if a['task'] not in expected_tasks:
                    raise ValueError(f'Unexpected task in {source}: {a["task"]}')
                counts[a['task']] += 1
                request = (a['task'], stable(a['schema']))
                answer = stable(a['ground_truth'])
                if request in existing:
                    if existing[request] != answer:
                        raise ValueError(f'Conflicting targets for {key}, {request}')
                    duplicate_annotations += 1
                    continue
                existing[request] = answer
                target.append({**a, 'id': len(target) + 1})
        inventory[source] = {'images': len(seen), 'annotations': sum(counts.values()), 'tasks': dict(counts)}
    return records, {'sources': inventory, 'duplicate_annotations_removed': duplicate_annotations}


def fingerprint(path):
    with Image.open(path) as image:
        image.load()
        rgb = image.convert('RGB')
        w, h = rgb.size
        digest = hashlib.sha256(f'{w}x{h}:RGB:'.encode() + rgb.tobytes()).hexdigest()
        gray = ImageOps.grayscale(rgb)
        horizontal = list(gray.resize((9, 8), Image.Resampling.LANCZOS).getdata())
        vertical = list(gray.resize((8, 9), Image.Resampling.LANCZOS).getdata())
        bits = [horizontal[y*9+x] > horizontal[y*9+x+1] for y in range(8) for x in range(8)]
        bits += [vertical[y*8+x] > vertical[(y+1)*8+x] for y in range(8) for x in range(8)]
        dhash = int(''.join('1' if b else '0' for b in bits), 2)
        thumb = gray.resize((64, 64), Image.Resampling.LANCZOS).tobytes()
    return {'sha256': digest, 'width': w, 'height': h, 'dhash': dhash, 'thumb': thumb}


def inspect_images(data, records):
    fingerprints, errors = {}, []
    for key in sorted(records):
        try:
            fingerprints[key] = fingerprint(Path(data) / key)
        except (OSError, ValueError) as e:
            errors.append({'image': key, 'error': str(e)})
    return fingerprints, errors


class Groups:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        self.parent[b] = a


def partition(records, fingerprints, seed=42, synthetic_ratios=(.8, .1, .1),
              val_ratio=.5, group_near=True, max_hamming=4, max_mae=2.5):
    """Exact duplicates are deduplicated; conservative near matches stay together.

    Evaluation takes precedence over training for a component spanning original
    MC-OCR splits. Training images in such components are excluded, not moved.
    """
    if set(records) != set(fingerprints):
        raise ValueError('All images must be inspected successfully before splitting')
    if len(synthetic_ratios) != 3 or min(synthetic_ratios) < 0 or abs(sum(synthetic_ratios)-1) > 1e-8 or not 0 <= val_ratio <= 1:
        raise ValueError('Invalid split ratios')
    groups = Groups(records)
    by_group, by_hash = defaultdict(list), defaultdict(list)
    for k, r in records.items():
        by_group[r['group']].append(k)
        by_hash[fingerprints[k]['sha256']].append(k)
    for members in [*by_group.values(), *by_hash.values()]:
        for k in members[1:]: groups.union(members[0], k)
    near = []
    keys = sorted(records)
    for i, a in enumerate(keys):
        x = fingerprints[a]
        for b in keys[i+1:]:
            y = fingerprints[b]
            if x['sha256'] == y['sha256']: continue
            distance = (x['dhash'] ^ y['dhash']).bit_count()
            if distance > max_hamming: continue
            ratio = (x['width'] * y['height']) / (x['height'] * y['width'])
            if not .98 <= ratio <= 1.02: continue
            mae = sum(abs(u-v) for u,v in zip(x['thumb'], y['thumb'])) / len(x['thumb'])
            if mae <= max_mae:
                near.append({'a': a, 'b': b, 'hamming': distance, 'mae': round(mae, 4)})
                if group_near: groups.union(a, b)
    components = defaultdict(list)
    for k in keys: components[groups.find(k)].append(k)
    # Determine eligibility before choosing exact-duplicate representatives.
    dropped, eligible = [], set(keys)
    for members in components.values():
        if any(records[k]['source'] == 'mcocr_val' for k in members):
            for k in members:
                if records[k]['source'] == 'mcocr_train':
                    eligible.remove(k)
                    dropped.append({'image': k, 'reason': 'train_overlaps_mcocr_evaluation_group'})
    priority = {'mcocr_val': 0, 'mcocr_train': 1, 'synthetic': 2}
    for members in by_hash.values():
        candidates = sorted(set(members) & eligible, key=lambda k: (priority[records[k]['source']], k))
        for k in candidates[1:]:
            eligible.remove(k)
            dropped.append({'image': k, 'reason': 'exact_pixel_duplicate', 'kept': candidates[0]})
    # Randomized groups; weighted by image count, not annotations.
    fixed, holdout, synthetic = {}, [], []
    for group, members in components.items():
        members = sorted(set(members) & eligible)
        if not members: continue
        owners = {records[k]['source'] for k in members}
        if 'mcocr_val' in owners:
            holdout.append((group, members))
        elif 'mcocr_train' in owners:
            fixed[group] = 'train'
        else:
            synthetic.append((group, members))
    def assign(items, names, ratios, rng):
        items = sorted(items)
        rng.shuffle(items)
        # Use cumulative targets and group midpoint to avoid splitting a group.
        total = sum(len(m) for _, m in items)
        bounds = [sum(ratios[:i+1])*total for i in range(len(names))]
        position = 0
        for group, members in items:
            midpoint = position + len(members)/2
            idx = next((i for i, bound in enumerate(bounds) if midpoint < bound), len(names)-1)
            fixed[group] = names[idx]
            position += len(members)
    assign(holdout, ('val', 'test'), (val_ratio, 1-val_ratio), random.Random(seed))
    assign(synthetic, SPLITS, synthetic_ratios, random.Random(seed+1))
    splits = {s: [] for s in SPLITS}
    membership = {}
    for k in sorted(eligible):
        group = groups.find(k)
        split = fixed[group]
        splits[split].append(records[k])
        membership[k] = split
    for row in near:
        row['cross_split'] = row['a'] in membership and row['b'] in membership and membership[row['a']] != membership[row['b']]
    return splits, {'excluded_images': dropped, 'near_duplicate_candidates': near,
                    'group_count': len(set(groups.find(k) for k in eligible)),
                    'groups': {k: groups.find(k) for k in sorted(eligible)}}


def project(record, annotation):
    return {'image': record['image'], 'task': annotation['task'],
            'schema_json': compact(annotation['schema']) if annotation['schema'] is not None else '',
            'ground_truth_json': compact(annotation['ground_truth'])}


def validate_messages(records, prompts):
    count = Counter()
    for r in records:
        for a in r['annotations']:
            record = project(r, a)
            messages = build_messages(record, r['image'], prompts, include_target=True)
            inference = build_messages(record, r['image'], prompts, include_target=False)
            if messages[:-1] != inference or messages[-1]['role'] != 'assistant' or json.loads(messages[-1]['content']) != a['ground_truth']:
                raise ValueError(f'Model-facing target mismatch: {r["image"]}, {a["id"]}')
            count[a['task']] += 1
    return dict(count)


def statistics(splits):
    result = {}
    for split, rows in splits.items():
        sources, tasks = Counter(), Counter()
        for r in rows:
            sources[r['source']] += 1
            tasks.update(a['task'] for a in r['annotations'])
        result[split] = {'images': len(rows), 'annotations': sum(tasks.values()),
                         'sources': dict(sources), 'tasks': dict(tasks)}
    return result


def export(data, output, splits, report, fingerprints):
    """Stage a new output; identical reruns are allowed, changed ones refused."""
    data, output = Path(data).resolve(), Path(output)
    if output.is_symlink(): raise ValueError('Output must not be a symlink')
    output = output.resolve()
    if output.parent != data or output.name in ('synthetic', 'MC-OCR', 'online'):
        raise ValueError('Output must be a new direct child of data, outside every source')
    files = {}
    provenance = []
    for split in SPLITS:
        rows = []
        for r in splits[split]:
            path = data / r['image']
            relative = Path(os.path.relpath(path, output / split)).as_posix()
            rows.append({'image': relative, 'annotations': r['annotations']})
            fp = fingerprints[r['image']]
            provenance.append({'image': r['image'], 'split': split, 'source': r['source'],
                               'group': report['groups'][r['image']], 'sha256': fp['sha256'],
                               'width': fp['width'], 'height': fp['height']})
        files[f'{split}/annotations.jsonl'] = ''.join(compact(r)+'\n' for r in rows)
    files['metadata/provenance.jsonl'] = ''.join(compact(r)+'\n' for r in provenance)
    files['metadata/report.json'] = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)+'\n'
    payload = {name: text.encode('utf-8') for name, text in files.items()}
    if output.exists():
        if output.is_dir() and all((output/n).is_file() and (output/n).read_bytes() == b for n,b in payload.items()):
            return 'unchanged'
        raise FileExistsError(f'{output} already exists with different content. Choose a new output name; nothing was overwritten.')
    # A temporary directory owned by this call only; no source directory is ever removed.
    with tempfile.TemporaryDirectory(prefix='.integration-', dir=data) as tmp:
        stage = Path(tmp) / 'export'
        for name, content in payload.items():
            file = stage / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
        # Reserve the destination exclusively. On Windows/POSIX, a competing
        # writer cannot be overwritten by this call.
        output.mkdir(exist_ok=False)
        for child in stage.iterdir():
            child.rename(output / child.name)
    return 'created'
