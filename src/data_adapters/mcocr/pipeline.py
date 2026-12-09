"""Build a minimal image-centric MC-OCR dataset without modifying the raw archive."""
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from .parsing import locate, read_csv, parse
from .conversion import extract
from .annotation import guided_annotations, apply_review, read_reviews, validate_guided
from src.data_generation.normalization import compact


def inspect_csv(csv_path):
    for row in read_csv(csv_path):
        try:
            fields, issues = extract(parse(row))
        except (ValueError, SyntaxError, TypeError, KeyError) as exc:
            fields, issues = {}, {'record': str(exc)}
        yield {'source_image_id': row['img_id'], 'fields': fields, 'issues': issues}


def split_for(digest, seed, weights):
    rng = random.Random(f'{seed}:{digest}')
    return rng.choices(['train', 'validation', 'test'], weights=weights)[0]


def build(raw, output, reviews=None, seed=42, schemas_per_image=3, splits=(.8, .1, .1), reviewed_only=False):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    csv_path, images = locate(raw)
    if output == raw or output in raw.parents or output == images or output in images.parents or images in output.parents:
        raise ValueError('Output must be separate from original images and archive root')
    if schemas_per_image < 1 or len(splits) != 3 or min(splits) < 0 or abs(sum(splits)-1) > 1e-9:
        raise ValueError('Invalid schemas_per_image or split weights')
    reviews = read_reviews(Path(reviews) if reviews else None)
    stats, issues, task_counts, split_counts = Counter(), Counter(), Counter(), Counter()
    seen_hashes, seen_ids = set(), set()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage generation; a failed build must not delete the preceding adapted dataset.
    with TemporaryDirectory(prefix='.mcocr-', dir=output.parent) as temp:
        stage = Path(temp) / 'adapted'
        (stage / 'images').mkdir(parents=True)
        with (stage / 'annotations.jsonl').open('w', encoding='utf-8', newline='\n') as f:
            for item in inspect_csv(csv_path):
                stats['source_rows'] += 1
                name = item['source_image_id']
                if Path(name).name != name or name in seen_ids:
                    issues['invalid_or_duplicate_source_id'] += 1
                    continue
                seen_ids.add(name)
                review = reviews.get(name)
                verified = bool(review and review.get('verified') is True)
                if reviewed_only and not verified:
                    stats['unreviewed_skipped'] += 1
                    continue
                issues.update(item['issues'].values())
                fields, extra = apply_review(item['fields'], review)
                anns = guided_annotations(fields, schemas_per_image, f'{seed}:{name}') + extra
                unique, signatures = [], set()
                for ann in anns:
                    if ann['task'] == 'part1_schema_guided':
                        validate_guided(ann['schema'], ann['ground_truth'])
                    sig = (ann['task'], compact(ann['schema']))
                    if sig in signatures:
                        # Two targets for the same schema must agree; prefer reviewed input below.
                        old = next(a for a in unique if (a['task'], compact(a['schema'])) == sig)
                        if old['ground_truth'] != ann['ground_truth']:
                            raise ValueError(f'Conflicting schema targets for {name}')
                        continue
                    signatures.add(sig)
                    unique.append(ann)
                if not unique:
                    stats['no_supported_annotations'] += 1
                    continue
                source = images / name
                if not source.is_file():
                    issues['missing_image'] += 1
                    continue
                try:
                    with Image.open(source) as im:
                        im.load()
                    digest = hashlib.sha256(source.read_bytes()).hexdigest()
                except (OSError, ValueError):
                    issues['unreadable_image'] += 1
                    continue
                if digest in seen_hashes:
                    stats['duplicate_images_skipped'] += 1
                    continue
                seen_hashes.add(digest)
                image_id = Path(name).stem
                split = split_for(digest, seed, splits)
                # Keep original image name and encoding, one copy per accepted image.
                shutil.copy2(source, stage / 'images' / name)
                for j, ann in enumerate(unique, 1):
                    ann['sample_id'] = f'{image_id}_{j:02d}'
                    task_counts[ann['task']] += 1
                # Only use L3 when an actual annotated table exists, not just because the image is a receipt.
                def level(v):
                    if isinstance(v, list): return 3
                    if isinstance(v, dict): return max([2]+[level(x) for x in v.values()])
                    return 1
                difficulty = max([1]+[level(v) for a in unique for v in a['ground_truth'].values()])
                f.write(compact({'image_id': image_id, 'image': f'images/{name}', 'split': split, 'difficulty': f'L{difficulty}', 'annotations': unique})+'\n')
                stats['accepted_images'] += 1
                stats['verified_images'] += int(verified)
                split_counts[split] += 1
        if set(reviews) - seen_ids:
            raise ValueError(f'Reviews reference unknown source IDs: {sorted(set(reviews) - seen_ids)[:10]}')
        if not stats['accepted_images']:
            raise RuntimeError(f'No eligible images; existing output preserved. Issues: {dict(issues)}')
        # Only replace a dedicated output directory containing our expected files.
        if output.exists() and (not output.is_dir() or any(p.name not in {'images', 'annotations.jsonl'} for p in output.iterdir())):
            raise ValueError(f'Output contains unrelated files: {output}')
        backup = Path(temp) / 'previous'
        if output.exists(): output.rename(backup)
        try:
            stage.rename(output)
        except OSError:
            if backup.exists(): backup.rename(output)
            raise
    return {**stats, 'task_counts': dict(task_counts), 'image_split_counts': dict(split_counts), 'field_or_record_issues': dict(issues)}
