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
            if not line.strip():
                continue
            row=json.loads(line)
            if split is None or row.get('split')==split:
                yield row


def read_records(dataset_root, split=None):
    """Expand image records; unsplit exports contain no fabricated split or difficulty."""
    root = Path(dataset_root)
    if (root/'annotations.jsonl').is_file():
        for row in read_images(root, split):
            for ann in row['annotations']:
                record = {'task': ann['task'], 'image': row['image'],
                          'schema_json': compact(ann['schema']) if ann.get('schema') is not None else '',
                          'ground_truth_json': compact(ann['ground_truth'])}
                # Preserve compatibility with legacy split-based synthetic exports.
                if 'sample_id' in ann:
                    record['sample_id'] = ann['sample_id']
                if 'difficulty' in row:
                    record['difficulty'] = row['difficulty']
                yield record
    else:
        paths = [root/'splits'/f'{split}.jsonl'] if split else sorted((root/'splits').glob('*.jsonl'))
        for path in paths:
            with path.open(encoding='utf8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if set(record) != OFFICIAL_COLUMNS:
                        raise ValueError('Unexpected record columns')
                    yield record


def build_messages(record,image,prompts,include_target=True):
    task=record['task']
    if task=='part1_schema_guided':
        part='part1'; user=prompts['part1_user'].replace('{schema}',record['schema_json'])
    elif task=='part2_schema_induction':
        part='part2'; user=prompts['part2_user']
    else:
        from src.data_adapters.mcocr.grounding import AUX_TASKS, auxiliary_messages
        if task not in AUX_TASKS:
            raise ValueError(f'Unknown task: {task}')
        return auxiliary_messages(record,image,include_target)
    result=[{'role':'system','content':prompts[part+'_system']},{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':user}]}]
    if include_target: result.append({'role':'assistant','content':record['ground_truth_json']})
    return result


def export_hf(dataset_root, destination):
    """Export unsplit Dataset or split DatasetDict without adding training metadata."""
    from datasets import Dataset, DatasetDict, Image as HFImage, Features, Value
    root = Path(dataset_root)
    features = Features({'image': HFImage(), 'task': Value('string'),
                         'schema_json': Value('string'), 'ground_truth_json': Value('string')})
    def make(split=None):
        rows = [{k: str(root/r[k]) if k == 'image' else r[k] for k in features}
                for r in read_records(root, split)]
        return Dataset.from_list(rows, features=features) if rows else Dataset.from_dict({k: [] for k in features}, features=features)
    names = sorted({r['split'] for r in read_images(root) if 'split' in r}) if (root/'annotations.jsonl').is_file() else [p.stem for p in sorted((root/'splits').glob('*.jsonl'))]
    dataset = DatasetDict({name: make(name) for name in names}) if names else make()
    dataset.save_to_disk(str(destination))
