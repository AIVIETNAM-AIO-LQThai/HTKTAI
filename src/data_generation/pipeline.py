"""Generate an exact number of accepted images; publish only completed datasets."""
import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from .knowledge import Knowledge
from .generation import Generator
from .counterfactuals import mutate
from .annotation import induction, guided, requests, retarget_requests, arithmetic
from .validation import validate_document, validate_annotation
from .normalization import compact
from .rendering import Renderer
from .grounding import visible_target, generate_auxiliary
from .dataset import jsonl, write_json, coverage, difficulty
from .token_budget import TokenProfiler


OUTPUTS = ('images', 'metadata', 'annotations.jsonl', 'generation_config.json')


def publish(stage, output, backup):
    """Replace only known generator outputs, restoring them if a move fails."""
    for name in OUTPUTS:
        if not (stage / name).exists():
            raise RuntimeError(f'Missing generated output: {name}')
    output.mkdir(parents=True, exist_ok=True)
    backup.mkdir()
    moved, installed = [], []
    try:
        for name in OUTPUTS:
            dst = output / name
            if dst.exists() or dst.is_symlink():
                dst.rename(backup / name)
                moved.append(name)
        for name in OUTPUTS:
            (stage / name).rename(output / name)
            installed.append(name)
    except Exception:
        for name in reversed(installed):
            (output / name).rename(stage / name)
        for name in reversed(moved):
            (backup / name).rename(output / name)
        raise


def run(root, config, output, balanced=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    config = copy.deepcopy(config)
    # Old configs can still be loaded; the requested count now means images.
    target = config.get('num_images', config.get('num_base_documents'))
    if not isinstance(target, int) or target < 1 or config['max_rows'] < 2 or config['guided_schemas_per_image'] < 1:
        raise ValueError('Invalid generation counts')
    if config.pop('renders_per_document', 1) != 1:
        raise ValueError('Each document must produce one image')
    config.pop('num_base_documents', None)
    config['num_images'] = target
    for key in ('splits', 'holdout_families', 'training_task_weights'):
        config.pop(key, None)
    public = (root / 'data/public').resolve()
    if output == public or output in public.parents or public in output.parents:
        raise ValueError('Output must not overlap data/public')
    config['output_dir'] = str(output.relative_to(root)) if output.is_relative_to(root) else str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.synthetic-', dir=output.parent) as tmp:
        work = Path(tmp)
        stage = work / 'dataset'
        stats = generate(root, config, stage, balanced)
        publish(stage, output, work / 'previous')
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return stats


def generate(root, config, output, balanced):
    target = config['num_images']
    k = Knowledge(root / 'resources')
    generator = Generator(k, config)
    rng = random.Random(config['seed'])
    profiler = TokenProfiler(config['token_budget'], root)
    (output / 'images').mkdir(parents=True)
    rejected, records, manifests, annotations = [], [], [], []
    request_rows, rendered, accepted_docs, image_rows = [], [], [], []
    hashes = set()
    base_attempts = 0
    max_attempts = max(100, target * 20)

    def validate(doc, reqs):
        validate_document(doc, k)
        validate_annotation(doc, induction(doc))
        for req in reqs:
            validate_annotation(doc, guided(doc, req), req)

    def accept(doc, reqs, renderer):
        image_id = f'{len(rendered) + 1:06d}'
        rel = f'images/{image_id}.png'
        path = output / rel
        try:
            result = renderer.render(doc, path, rng.randrange(2**32), image_id)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError('Duplicate image bytes')
            options = [('part2_schema_induction', None, induction(doc))]
            options += [('part1_schema_guided', req, guided(doc, req)) for req in reqs]
            staged, seen_schemas = [], set()
            diff = difficulty(doc)
            level = 'L3' if diff['table_count'] else 'L2' if diff['section_count'] else 'L1'
            for task, req, ann in options:
                validate_annotation(doc, ann, req)
                ann = visible_target(ann, result['evidence'])
                validate_annotation(doc, ann, req, evidence=result['evidence'])
                schema = compact(req.schema) if req else ''
                if (task, schema) in seen_schemas:
                    continue
                seen_schemas.add((task, schema))
                sid = f'sample_{len(records) + len(staged) + 1:06d}'
                record = {'sample_id': sid, 'task': task, 'difficulty': level,
                          'image': rel, 'schema_json': schema, 'ground_truth_json': compact(ann.target)}
                tokens = profiler.measure(record, path)
                if tokens.get('fits') is False:
                    rejected.append({'stage': 'token_budget', 'document_id': doc.document_id,
                                     'task': task, 'reason': 'Sequence or target exceeds configured budget', 'tokens': tokens})
                    continue
                manifest = {'sample_id': sid, 'task': task, 'base_doc_id': doc.base_doc_id,
                            'document_id': doc.document_id, 'image_id': image_id, 'family_id': doc.family_id,
                            'domain': doc.domain, 'profile': doc.profile, 'register': doc.register,
                            'seed': doc.seed, 'template_family': result['render_spec']['template_family'],
                            'schema_mode': req.mode if req else 'induction', 'difficulty': diff,
                            'tokens': tokens, 'validation': {'canonical': 'passed', 'annotation': 'passed',
                            'render_dom_geometry': 'passed', 'legibility': 'not_independently_verified',
                            'token_budget': 'passed' if tokens['status'] == 'measured' else 'not_measured'},
                            'request_id': req.request_id if req else None}
                if doc.computations:
                    manifest['arithmetic_validity'] = [arithmetic(doc, c) for c in doc.computations]
                staged.append((record, manifest, {'sample_id': sid, 'request_id': req.request_id if req else None,
                                                 'target': ann.target, 'groundings': ann.groundings}))
            if {r['task'] for r, _, _ in staged} != {'part1_schema_guided', 'part2_schema_induction'}:
                raise ValueError('Image needs at least one accepted annotation for each task')
            for aux in generate_auxiliary(doc, result, config.get('auxiliary_limits', {}), doc.seed):
                task=aux['task']; sid=f'sample_{len(records)+len(staged)+1:06d}'
                record={'sample_id':sid,'task':task,'image':rel,'schema_json':compact(aux['schema']),
                        'ground_truth_json':compact(aux['ground_truth'])}
                tokens=profiler.measure(record,path)
                if tokens.get('fits') is False:
                    rejected.append({'stage':'token_budget','document_id':doc.document_id,'task':task,'reason':'Auxiliary exceeds token budget','tokens':tokens})
                    continue
                manifest={'sample_id':sid,'task':task,'base_doc_id':doc.base_doc_id,'document_id':doc.document_id,
                          'image_id':image_id,'family_id':doc.family_id,'domain':doc.domain,'profile':doc.profile,
                          'register':doc.register,'seed':doc.seed,'template_family':result['render_spec']['template_family'],
                          'schema_mode':aux['schema'].get('relation',aux['schema'].get('mode',task)), 'tokens':tokens}
                staged.append((record,manifest,{'sample_id':sid,'target':aux['ground_truth'],'groundings':[]}))
        except ValueError as exc:
            rejected.append({'stage': 'render_or_export', 'document_id': doc.document_id,
                             'seed': doc.seed, 'reason': str(exc)})
            path.unlink(missing_ok=True)
            return False
        hashes.add(digest)
        result.update(image_path=rel, sha256=digest)
        rendered.append(result)
        image_rows.append({'image': rel, 'annotations': [
            {'id': i, 'task': r['task'], 'schema': json.loads(r['schema_json']) if r['schema_json'] else None,
             'ground_truth': a['target']} for i,(r,_,a) in enumerate(staged,1)]})
        accepted_docs.append(doc)
        request_rows.extend({'document_id': doc.document_id, **asdict(req)} for req in reqs)
        for record, manifest, ann in staged:
            records.append(record)
            manifests.append(manifest)
            annotations.append(ann)
        if len(rendered) % 10 == 0 or len(rendered) == target:
            print(f'Accepted {len(rendered)}/{target} images; {len(records)} task records', flush=True)
        return True

    with Renderer(root / 'templates', config['rendering']) as renderer:
        while len(rendered) < target:
            if base_attempts >= max_attempts:
                recent = [x['reason'] for x in rejected[-3:]]
                raise RuntimeError(f'Accepted {len(rendered)}/{target} images after {base_attempts} attempts. Recent errors: {recent}')
            base_attempts += 1
            i = len(rendered) + 1
            force = k.families[(base_attempts - 1) % len(k.families)]['family_id'] if balanced else None
            negative = (base_attempts > len(k.families) and base_attempts % 5 == 1) if balanced else None
            seed = rng.randrange(2**32)
            try:
                doc = generator.generate(i, seed, force, negative)
                reqs = requests(doc, k, config, rng.randrange(2**32))
                validate(doc, reqs)
            except ValueError as exc:
                rejected.append({'stage': 'canonical', 'attempt': base_attempts, 'seed': seed, 'reason': str(exc)})
                continue
            if not accept(doc, reqs, renderer):
                continue
            if len(rendered) >= target or rng.random() >= config['counterfactual_probability']:
                continue
            try:
                variant_id = f'doc_{len(rendered) + 1:06d}'
                variant = mutate(doc, k, rng.randrange(2**32), document_id=variant_id)
                if variant is None:
                    continue
                vreqs = retarget_requests(reqs, variant)
                validate(variant, vreqs)
                kind = variant.metadata['counterfactual']['type']
                invariant = kind in ('column_order', 'section_order', 'orthographic')
                if (induction(variant).target == induction(doc).target) != invariant:
                    raise ValueError('Unexpected counterfactual induction change')
                if kind in ('label', 'orthographic', 'column_order', 'section_order', 'table_label'):
                    if any(guided(doc, a).target != guided(variant, b).target for a, b in zip(reqs, vreqs)):
                        raise ValueError('Invariant guided target changed')
                accept(variant, vreqs, renderer)
            except ValueError as exc:
                rejected.append({'stage': 'counterfactual', 'document_id': doc.document_id, 'reason': str(exc)})

    base_docs = list({d.base_doc_id: d for d in accepted_docs if 'counterfactual' not in d.metadata}.values())
    jsonl(output / 'annotations.jsonl', image_rows)
    for name, rows in [('documents', [d.to_dict() for d in accepted_docs]), ('requests', request_rows),
                       ('groundings', annotations), ('manifest', manifests), ('render_evidence', rendered), ('rejections', rejected)]:
        jsonl(output / 'metadata' / f'{name}.jsonl', rows)
    write_json(output / 'metadata/coverage.json', coverage(accepted_docs, manifests))
    write_json(output / 'generation_config.json', config)
    stats = {'requested_images': target, 'accepted_images': len(rendered), 'rendered_images': len(rendered),
             'accepted_base_documents': len(base_docs), 'accepted_canonical_documents': len(accepted_docs),
             'counterfactual_images': len(accepted_docs) - len(base_docs), 'base_attempts': base_attempts,
             'task_records': len(records), 'task_counts': dict(Counter(r['task'] for r in records)),
             'profile_counts': dict(Counter(d.profile for d in accepted_docs)),
             'family_counts': dict(Counter(d.family_id for d in accepted_docs)),
             'rejection_counts': dict(Counter(x['stage'] for x in rejected)),
             'token_profiling_enabled': profiler.enabled, 'manual_legibility_audit': 'not_performed'}
    write_json(output / 'metadata/statistics.json', stats)
    write_json(output / 'metadata/validation_report.json', {'accepted_images': len(rendered), 'accepted_records': len(records),
               'rejections': len(rejected), 'checks': ['canonical source state', 'unique normalized keys', 'request shape',
               'leaf grounding', 'rendered DOM text', 'bounding-box containment', 'unique image hashes', 'both primary tasks per image', 'auxiliary full-image coordinates', 'controlled occlusion target masking',
               'exact image count'], 'limitations': ['DOM checks do not prove human/model legibility',
               'Official scorer and exact prompts not bundled', 'Semantic aliases and family plausibility require human review']})
    resource_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for directory in ('resources', 'templates', 'src', 'configs') for p in (root / directory).rglob('*')
                       if p.is_file() and p.suffix in ('.json', '.html', '.py')}
    write_json(output / 'metadata/resource_hashes.json', resource_hashes)
    return stats


def main():
    parser = argparse.ArgumentParser(description='Generate an exact number of Vietnamese document images with paired JSON targets.')
    parser.add_argument('--config', default='configs/generation.json')
    parser.add_argument('--output')
    parser.add_argument('--num-images', type=int)
    parser.add_argument('--num-documents', type=int, help='Deprecated alias for --num-images')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--balanced', action='store_true', help='Cycle through document families for coverage tests.')
    parser.add_argument('--profile-tokens', action='store_true')
    args = parser.parse_args()
    root = Path.cwd()
    config = json.loads((root / args.config).read_text(encoding='utf8'))
    if args.num_images is not None:
        config['num_images'] = args.num_images
    elif args.num_documents is not None:
        config['num_images'] = args.num_documents
    if args.seed is not None:
        config['seed'] = args.seed
    if args.profile_tokens:
        config['token_budget']['enabled'] = True
    run(root, config, root / (args.output or config['output_dir']), args.balanced)


if __name__ == '__main__':
    main()
