"""Strict model-facing projection: never pass canonical documents or metadata to the VLM."""
import json
from pathlib import Path
from PIL import Image
from .normalization import compact

OFFICIAL_COLUMNS={'sample_id','task','difficulty','image','schema_json','ground_truth_json'}

def read_images(dataset_root, split=None):
    """Read the image-centric dataset, one entry per rendered image."""
    with (Path(dataset_root)/'annotations.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            if split is None or row['split']==split:
                yield row


def read_records(dataset_root,split):
    """Expand images into official six-column task records only when needed."""
    root=Path(dataset_root)
    if (root/'annotations.jsonl').is_file():
        for row in read_images(root,split):
            for ann in row['annotations']:
                yield {'sample_id':ann['sample_id'],'task':ann['task'],'difficulty':row['difficulty'],'image':row['image'],'schema_json':compact(ann['schema']) if ann['schema'] is not None else '', 'ground_truth_json':compact(ann['ground_truth'])}
    else:
        # Existing datasets generated before the image-centric export remain readable.
        with (root/'splits'/f'{split}.jsonl').open(encoding='utf8') as f:
            for line in f:
                record=json.loads(line)
                if set(record)!=OFFICIAL_COLUMNS: raise ValueError('Unexpected record columns')
                yield record


def build_messages(record,image,prompts,include_target=True):
    task=record['task']
    if task=='part1_schema_guided':
        part='part1'; user=prompts['part1_user'].replace('{schema}',record['schema_json'])
    elif task=='part2_schema_induction':
        part='part2'; user=prompts['part2_user']
    else: raise ValueError(f'Unknown task: {task}')
    result=[{'role':'system','content':prompts[part+'_system']},{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':user}]}]
    if include_target: result.append({'role':'assistant','content':record['ground_truth_json']})
    return result


def export_hf(dataset_root,destination):
    """Optional: requires datasets. Produces image-feature DatasetDict, not metadata."""
    from datasets import Dataset,DatasetDict,Image as HFImage,Features,Value
    root=Path(dataset_root); features=Features({k:HFImage() if k=='image' else Value('string') for k in sorted(OFFICIAL_COLUMNS)})
    splits={}
    names=list(json.loads((root/'generation_config.json').read_text(encoding='utf8'))['splits']) if (root/'annotations.jsonl').is_file() else [p.stem for p in sorted((root/'splits').glob('*.jsonl'))]
    for name in names:
        rows=[{**r,'image':str(root/r['image'])} for r in read_records(root,name)]
        splits[name]=Dataset.from_list(rows,features=features) if rows else Dataset.from_dict({k:[] for k in features},features=features)
    DatasetDict(splits).save_to_disk(str(destination))
