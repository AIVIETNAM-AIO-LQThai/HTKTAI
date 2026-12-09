"""End-to-end image quota, rejection, split, and rerun checks with Chromium."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data_generation.pipeline import run
from data_generation.rendering import Renderer
from data_generation.training import read_images, read_records


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def check(output, count):
    rows = list(read_images(output))
    ids = [f'{i:06d}' for i in range(1, count + 1)]
    assert [r['image_id'] for r in rows] == ids
    assert sorted(p.name for p in (output / 'images').glob('*.png')) == [f'{i}.png' for i in ids]
    docs = read_jsonl(output / 'metadata/documents.jsonl')
    assert [d['document_id'] for d in docs] == [f'doc_{i}' for i in ids]
    assert not (output / 'canonical').exists()
    assert len({hashlib.sha256((output / r['image']).read_bytes()).hexdigest() for r in rows}) == count
    groups = {}
    for doc, row in zip(docs, rows):
        assert groups.setdefault(doc['base_doc_id'], row['split']) == row['split']
        if 'counterfactual' in doc['metadata']:
            parent = doc['metadata']['counterfactual']['parent_document_id']
            assert parent in {d['document_id'] for d in docs}
        assert {a['task'] for a in row['annotations']} == {'part1_schema_guided', 'part2_schema_induction'}
    records = [r for s in ('train', 'validation', 'test') for r in read_records(output, s)]
    assert len(records) == sum(len(r['annotations']) for r in rows)
    assert len({r['sample_id'] for r in records}) == len(records)
    return docs, rows


def main():
    cfg = json.loads((ROOT / 'configs/generation.json').read_text(encoding='utf8'))
    cfg.update(num_images=17, counterfactual_probability=1.0, holdout_families=['deposit_receipt'])
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / 'synthetic'
        public = Path(tmp) / 'public'
        public.mkdir()
        (public / 'golden.txt').write_text('preserve')
        output.mkdir()
        (output / 'notes.txt').write_text('preserve')
        render = Renderer.render
        failed = False

        def reject_first(self, doc, path, seed, image_id):
            nonlocal failed
            result = render(self, doc, path, seed, image_id)
            if not failed:
                failed = True
                raise ValueError('Intentional rendering rejection')
            return result

        with patch.object(Renderer, 'render', reject_first):
            stats = run(ROOT, cfg, output, balanced=True)
        docs, rows = check(output, 17)
        assert stats['accepted_images'] == 17 and stats['counterfactual_images'] > 0
        assert stats['rejection_counts']['render_or_export'] >= 1
        for d, row in zip(docs, rows):
            if d['family_id'] in cfg['holdout_families']:
                assert row['split'] == 'test'
        cfg['num_images'] = 5
        run(ROOT, cfg, output, balanced=True)
        docs, rows = check(output, 5)
        assert any(d['family_id'] in cfg['holdout_families'] for d in docs)
        assert all(r['split'] == 'test' for d, r in zip(docs, rows) if d['family_id'] in cfg['holdout_families'])
        old = (output / 'annotations.jsonl').read_bytes()
        with patch('data_generation.pipeline.generate', side_effect=RuntimeError('Intentional generation failure')):
            try:
                run(ROOT, cfg, output)
            except RuntimeError as exc:
                assert 'Intentional generation failure' in str(exc)
            else:
                raise AssertionError('Expected generation failure')
        assert (output / 'annotations.jsonl').read_bytes() == old
        check(output, 5)
        assert (output / 'notes.txt').read_text() == 'preserve'
        assert (public / 'golden.txt').read_text() == 'preserve'
    print('PASS: exact image quotas (17, 5), rejection replacement, both tasks, unique IDs, grouped splits, reruns, failure preservation.')


if __name__ == '__main__':
    main()
