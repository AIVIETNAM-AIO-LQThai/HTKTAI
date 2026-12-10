"""Local smoke tests: no original MC-OCR files are required."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_adapters.mcocr.grounding import (
    alignment, auxiliary_messages, build, compact, inventory, jsonl, load_resources,
    numeric_ambiguity, parse_kie, parse_polygons, process_document, reviewed_evidence,
)
from src.data_generation.training import build_messages, read_records


def main():
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / 'MC-OCR'
        adapted = raw / 'adapted'
        rot = raw / 'rotation_corrector' / 'rotation_corrector'
        kie = raw / 'kie_data' / 'kie_data'
        crop_root = raw / 'text_recognition_mcocr_data' / 'text_recognition_mcocr_data'
        for p in (adapted/'images', rot/'imgs', rot/'txt', kie/'images', kie/'boxes_and_transcripts',crop_root):
            p.mkdir(parents=True)
        stem='receipt'
        image=Image.new('RGB',(300,220),'white')
        draw=ImageDraw.Draw(image)
        draw.text((20,40),'Total',fill='black')
        draw.text((180,40),'2,442,000',fill='black')
        draw.text((20,90),'VISA',fill='black')
        draw.text((180,90),'2,442,000',fill='black')
        image.save(adapted/'images'/f'{stem}.png')
        image.save(rot/'imgs'/f'{stem}.png')
        image.save(kie/'images'/f'{stem}.png')
        image.crop((20,35,90,55)).save(crop_root/f'{stem}_0.png')
        polys=['20,35,90,35,90,55,20,55', '175,35,270,35,270,55,175,55',
               '20,85,90,85,90,105,20,105', '175,85,270,85,270,105,175,105']
        (rot/'txt'/f'{stem}.txt').write_text('\n'.join(p+',' for p in polys))
        (kie/'boxes_and_transcripts'/f'{stem}.tsv').write_text('\n'.join(f'{i},{p},{t},OTHER' for i,(p,t) in enumerate(zip(polys,['Total','2,442,000','VISA','2,442,000']))))
        records=[{'image':f'images/{stem}.png','annotations':[]},{'image':'images/deleted.png','annotations':[]}]
        (adapted/'annotations.jsonl').write_text('\n'.join(compact(r) for r in records))
        review={'image':f'train_images/{stem}.png','nodes':[
            {'type':'field','label':'Total','concept':'total_amount','value':'2,442,000','state':'present'},
            {'type':'field','label':'VISA','concept':'card_payment','value':'2,442,000','state':'present'},
            {'type':'field','label':'Discount','concept':'discount_amount','value':'50,000','state':'present'},
            {'type':'field','label':None,'concept':'promotion_amount','value':'-50,000','state':'present'}], 'issues':[]}
        (raw/'reviews.jsonl').write_text(compact(review))
        (raw/'text_recognition_train_data.txt').write_text(f'{stem}_0.png\tTotal\ndeleted_0.png\tMissing\n')
        resources=load_resources(raw)
        assert inventory(resources)['available_adapted_images']==1
        assert inventory(resources)['missing_adapted_images']==1
        assert inventory(resources)['manifest_candidates']==1
        assert parse_kie(kie/'boxes_and_transcripts'/f'{stem}.tsv')[1]['text']=='2,442,000'
        assert len(parse_polygons(rot/'txt'/f'{stem}.txt'))==4
        assert numeric_ambiguity('50,000',reviewed_evidence(review))
        assert alignment(np.array(image),np.array(image))[1]=='same_raster'
        result=process_document(resources,stem)
        assert result['stats']['grounded_regions']==4
        assert 'crops' not in result
        assert result['stats']['crop_spatial_matches']==1
        targets={a['schema']['concept']:a['ground_truth']['bbox'] for a in result['annotations'] if a['task']=='text_grounding' and a['schema'].get('mode')=='semantic_value'}
        assert targets['total_amount']==[583,159,900,250] and targets['card_payment']==[583,386,900,477]
        manual=raw/'grounding_reviews.jsonl'
        manual.write_text(compact({'image':f'adapted/images/{stem}.png','regions':[{'bbox':[10,10,100,100],'relevance':'irrelevant','visibility':'empty'}]}))
        output=raw/'grounding'
        old=(adapted/'annotations.jsonl').read_bytes()
        output.mkdir()
        (output/'parents.jsonl').write_text('legacy crop mapping')
        stats=build(resources,output,manual)
        assert stats['exported_parent_documents']==1
        assert stats['task_counts']['relevance_classification']==stats['task_counts']['occlusion_detection']==1
        first=(output/'annotations.jsonl').read_bytes()
        build(resources,output,manual)
        assert (output/'annotations.jsonl').read_bytes()==first
        assert (adapted/'annotations.jsonl').read_bytes()==old
        assert all((output/r['image']).is_file() for r in jsonl(output/'annotations.jsonl'))
        assert not (output/'parents.jsonl').exists()
        rows=jsonl(output/'annotations.jsonl')
        assert stats['output_images']==len(rows)==1
        assert (output/rows[0]['image']).resolve()==(adapted/'images'/f'{stem}.png').resolve()
        assert all(a['schema']['bbox'] for a in rows[0]['annotations'] if a['task']=='text_recognition')
        assert stats['task_counts']['text_recognition']==4
        # A valid crop alone cannot generate a model input without a spatial match.
        saved=resources['indexes']['rotation_boxes'].pop(stem)
        unmatched=process_document(resources,stem)
        assert unmatched['annotations']==[] and unmatched['stats']['crop_spatial_unresolved']==1
        resources['indexes']['rotation_boxes'][stem]=saved
        # Crop evidence alone can corroborate a region, even without KIE.
        saved=resources['indexes']['kie_boxes'].pop(stem)
        crop_evidence=process_document(resources,stem)
        assert crop_evidence['stats']['grounded_regions']==1
        assert any(a['task']=='text_recognition' and a['ground_truth']=={'text':'Total'} for a in crop_evidence['annotations'])
        resources['indexes']['kie_boxes'][stem]=saved
        for record in read_records(output):
            msg=build_messages(record,str(output/record['image']),{})
            assert json.loads(msg[-1]['content'])==json.loads(record['ground_truth_json'])
        msg=build_messages({'task':'part1_schema_guided','schema_json':'{"a":"string | null"}','ground_truth_json':'{"a":null}'},'image',{'part1_system':'system','part1_user':'{schema}'})
        assert msg[-1]['content']=='{"a":null}'
        assert len(msg)==3
    print('Grounding smoke tests passed.')


if __name__=='__main__':
    main()
