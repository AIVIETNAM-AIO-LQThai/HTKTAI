"""End-to-end generation, full-image annotations, visibility and safe reruns."""
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_generation.pipeline import run
from src.data_generation.rendering import Renderer
from src.data_generation.training import read_images, read_records, build_messages, AUX_TASKS
from src.data_generation.grounding import normalized
from src.data_generation.models import from_dict
from src.data_generation.annotation import induction, guided
from src.data_generation.models import Request


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def check(output, count):
    rows=list(read_images(output)); docs=read_jsonl(output/'metadata/documents.jsonl')
    evidence=read_jsonl(output/'metadata/render_evidence.jsonl')
    reqs=read_jsonl(output/'metadata/requests.jsonl')
    assert len(rows)==len(docs)==len(evidence)==count
    assert len(list((output/'images').glob('*.png')))==count
    counts=Counter(); states=Counter(); relations=Counter(); relevance=Counter(); masked=0
    for row,doc,ev in zip(rows,docs,evidence):
        assert set(row)=={'image','annotations'}
        assert row['image']==ev['image_path']
        assert Image.open(output/row['image']).size==(ev['width'],ev['height'])
        anns=row['annotations']; assert [a['id'] for a in anns]==list(range(1,len(anns)+1))
        assert {'part1_schema_guided','part2_schema_induction'}<={a['task'] for a in anns}
        ref={tuple([e['node_id'],e['component'],e.get('row_id'),e.get('column_id')]):e for e in ev['evidence']}
        visible={tuple(normalized(e['bbox'],ev['width'],ev['height'])):e for e in ev['evidence'] if e['visibility']=='visible' and e['text'].strip()}
        canonical=from_dict(doc)
        for a in anns:
            assert set(a)=={'id','task','schema','ground_truth'}; counts[a['task']]+=1
            s,t=a['schema'],a['ground_truth']
            if a['task']=='text_recognition':
                e=visible[tuple(s['bbox'])]; assert e['text'].strip()==t['text'] and e.get('relevance')=='relevant'
            elif a['task']=='occlusion_detection': states[t['visibility']]+=1
            elif a['task']=='relevance_classification': relevance[t['relevance']]+=1
            elif a['task']=='layout_grounding': relations[s['relation']]+=1
            elif a['task']=='text_grounding': assert tuple(t['bbox']) in visible
            else:
                original=induction(canonical) if s is None else guided(canonical,next(Request(**{k:v for k,v in q.items() if k!='document_id'}) for q in reqs if q['document_id']==doc['document_id'] and q['schema']==s))
                for g in original.groundings:
                    path=g['target_path']; source=g['source_ref']
                    if g['component']!='value' or source is None: continue
                    k=(source['node_id'],'value',source['row_id'],source['column_id']) if isinstance(source,dict) else (source,'value',None,None)
                    if ref[k]['visibility'] in ('fully_occluded','partially_occluded'):
                        v=t; old=original.target
                        for p in path: v=v[p]; old=old[p]
                        assert v is None and old is not None; masked+=1
        assert len({(a['task'],json.dumps(a['schema'],sort_keys=True)) for a in anns})==len(anns)
    prompts=json.loads((ROOT/'configs/prompts.json').read_text(encoding='utf8'))
    for r in read_records(output): assert build_messages(r,r['image'],prompts)[-1]['content']==r['ground_truth_json']
    return counts,states,relations,relevance,masked


def main():
    cfg=json.loads((ROOT/'configs/generation.json').read_text(encoding='utf8'))
    cfg.update(num_images=24,counterfactual_probability=.8,negative_probability=0)
    cfg['rendering'].update(occlusion_probability=1,distractor_probability=1,watermark_probability=1)
    with TemporaryDirectory() as tmp:
        output=Path(tmp)/'synthetic'; output.mkdir(); (output/'notes.txt').write_text('preserve')
        stats=run(ROOT,cfg,output,balanced=True)
        counts,states,relations,relevance,masked=check(output,24)
        assert AUX_TASKS<=counts.keys() and {'relevant','irrelevant'}<=relevance.keys()
        assert states['fully_occluded']+states['partially_occluded']>0 and masked>0
        assert {'label_value','same_row','same_column','section_membership','table_membership'}<=relations.keys()
        print('Coverage:',counts,states,relations,relevance,'masked extraction leaves:',masked)
        cfg['num_images']=5; run(ROOT,cfg,output,balanced=True); check(output,5)
        old=(output/'annotations.jsonl').read_bytes()
        with patch('src.data_generation.pipeline.generate',side_effect=RuntimeError('Intentional failure')):
            try: run(ROOT,cfg,output)
            except RuntimeError as exc: assert str(exc)=='Intentional failure'
            else: raise AssertionError('Expected failure')
        assert (output/'annotations.jsonl').read_bytes()==old and (output/'notes.txt').read_text()=='preserve'
    print('PASS: exact quotas, final-image geometry, occlusion targets, all auxiliary tasks, prompt routing, safe reruns.')


if __name__=='__main__': main()
