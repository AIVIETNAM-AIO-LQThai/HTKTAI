"""Compile independent reviews; never import original CSV labels as ground truth."""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from src.data_generation.normalization import compact
from .parsing import inventory, read_reviews
from .annotation import compile_review, load_aliases, PART1, PART2


def inspect_reviews(raw, reviews=None):
    raw = Path(raw)
    sources = inventory(raw)
    rows = read_reviews(reviews or raw / 'reviews.jsonl')
    return {'source_images': dict(Counter(p.split('/')[0] for p in sources)),
            'reviewed_images': dict(Counter(p.split('/')[0] for p in rows)),
            'missing_source_images': sorted(set(rows)-set(sources)),
            'unreviewed_images': sorted(set(sources)-set(rows)),
            'reviews_with_issues': sum(bool(r.get('issues')) for r in rows.values())}


def compile_reviews(reviews, schemas_per_image=2, seed=42, concepts=None, unnamed_product_key='hang_hoa'):
    if schemas_per_image < 1:
        raise ValueError('schemas_per_image must be positive')
    aliases = load_aliases(concepts)
    result, diagnostics = {}, {}
    for name, review in read_reviews(reviews).items():
        try:
            anns, issues = compile_review(review, aliases, schemas_per_image, seed, unnamed_product_key)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{name}: {exc}') from exc
        result[name] = anns
        if issues:
            diagnostics[name] = issues
    return result, diagnostics


def build(raw, output, reviews=None, seed=42, schemas_per_image=2, concepts=None, unnamed_product_key='hang_hoa'):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if output != raw / 'adapted':
        # Dedicated output may also be a sibling, but never a raw source folder or ancestor.
        if output == raw or output in raw.parents or any((raw / f) == output or (raw / f) in output.parents for f in ('train_images', 'val_images')):
            raise ValueError('Output must be separate from original images')
    reviews = Path(reviews) if reviews else raw / 'reviews.jsonl'
    compiled, diagnostics = compile_reviews(reviews, schemas_per_image, seed, concepts, unnamed_product_key)
    sources = inventory(raw)
    missing = sorted(set(compiled) - set(sources))
    if missing:
        raise FileNotFoundError(f'{len(missing)} reviewed image paths missing; first paths: {missing[:8]}')
    if not compiled:
        raise ValueError('No review records')
    if output.exists() and (not output.is_dir() or any(p.name not in {'images', 'annotations.jsonl'} for p in output.iterdir())):
        raise ValueError(f'Output contains unrelated files: {output}')
    stats, tasks = Counter(), Counter()
    seen_hashes, names = {}, set()
    duplicates, conflicts = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.mcocr-', dir=output.parent) as temp:
        stage = Path(temp) / 'adapted'
        (stage / 'images').mkdir(parents=True)
        with (stage / 'annotations.jsonl').open('w', encoding='utf-8', newline='\n') as f:
            for name, annotations in compiled.items():
                source = sources[name]
                with Image.open(source) as im:
                    im.verify()
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                if digest in seen_hashes:
                    previous = seen_hashes[digest]
                    duplicates.append((previous, name))
                    if compiled[previous][0]['ground_truth'] != annotations[0]['ground_truth']:
                        conflicts.append((previous, name))
                    # Keep one image per byte-identical file; report conflicts for adjudication.
                    continue
                seen_hashes[digest] = name
                filename = source.name
                if filename in names:
                    filename = f'{name.split("/")[0]}_{filename}'
                if filename in names:
                    raise ValueError(f'Output filename collision: {filename}')
                names.add(filename)
                shutil.copy2(source, stage / 'images' / filename)
                f.write(compact({'image': f'images/{filename}', 'annotations': annotations})+'\n')
                stats['accepted_images'] += 1
                tasks.update(a['task'] for a in annotations)
                stats['empty_part2_targets'] += int(not annotations[0]['ground_truth'])
        backup = Path(temp) / 'previous'
        if output.exists():
            output.rename(backup)
        try:
            stage.rename(output)
        except OSError:
            if backup.exists():
                backup.rename(output)
            raise
    return {**stats, 'reviewed_images': len(compiled), 'source_images': len(sources),
            'unreviewed_images': len(set(sources)-set(compiled)), 'task_counts': dict(tasks),
            'duplicate_images_skipped': len(duplicates), 'duplicate_pairs': duplicates,
            'duplicate_review_conflicts': conflicts, 'conversion_diagnostics': diagnostics}
