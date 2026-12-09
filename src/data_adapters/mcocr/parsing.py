"""Parse the original labelled CSV; never read validation placeholders as targets."""
import ast
import csv
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = {'SELLER': 15, 'ADDRESS': 16, 'TIMESTAMP': 17, 'TOTAL_COST': 18}

@dataclass(frozen=True)
class Segment:
    text: str
    category: str
    bbox: tuple

    @property
    def cy(self):
        return self.bbox[1] + self.bbox[3] / 2


def locate(raw):
    raw = Path(raw)
    csvs = sorted(raw.rglob('mcocr_train_df.csv'))
    dirs = sorted(p for p in raw.rglob('train_images') if p.is_dir() and any(x.is_file() and x.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp') for x in p.iterdir()))
    if len(csvs) != 1 or len(dirs) != 1:
        raise ValueError(f'Expected one training CSV and one original train_images leaf; found {csvs}, {dirs}')
    return csvs[0], dirs[0]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def parse(row):
    if not row['anno_texts'].strip():
        raise ValueError('empty_annotation')
    texts = row['anno_texts'].split('|||')
    labels = row['anno_labels'].split('|||')
    polygons = ast.literal_eval(row['anno_polygons'])
    if not len(texts) == len(labels) == len(polygons) == int(row['anno_num']):
        raise ValueError('alignment_mismatch')
    result = []
    for text, label, polygon in zip(texts, labels, polygons):
        if label == 'TOTAL_TOTAL_COST':
            label = 'TOTAL_COST'
        if CATEGORIES.get(label) != polygon['category_id']:
            raise ValueError('category_mismatch')
        x, y, w, h = polygon['bbox']
        if w <= 0 or h <= 0:
            raise ValueError('invalid_bbox')
        result.append(Segment(text.strip(), label, (x, y, w, h)))
    return result
