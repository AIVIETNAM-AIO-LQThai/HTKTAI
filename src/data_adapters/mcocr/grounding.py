"""Full-document spatial supervision; OCR crops are alignment evidence only."""
import json
import re
import unicodedata
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
AUX_TASKS = {'text_recognition', 'text_grounding', 'layout_grounding',
             'relevance_classification', 'occlusion_detection'}


def jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def normalized(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def key(text):
    # Matching only; never rewrite the supervised transcription.
    return normalized(text).strip().rstrip(':').strip()


def folder(raw, name, sub=None):
    roots = [raw / name / name, raw / name]
    candidates = [p / sub if sub else p for p in roots]
    return next((p for p in candidates if p.is_dir()), candidates[0])


def index(path, extensions):
    out = {}
    if path.is_dir():
        for p in sorted(path.iterdir()):
            if p.is_file() and p.suffix.lower() in extensions:
                if p.stem in out:
                    raise ValueError(f'Ambiguous basename in {path}: {p.stem}')
                out[p.stem] = p
    return out


def resolve_review_file(raw, split, review_file=None):
    """Same split membership rule as notebook 04; never pool document reviews."""
    raw = Path(raw)
    folder_name = f'{split}_images'
    def belongs(path):
        rows = jsonl(path)
        return bool(rows) and all(isinstance(r.get('nodes'), list) and
            r['image'].replace('\\', '/').split('/')[0] == folder_name for r in rows)
    if review_file is not None:
        path = raw / review_file
        if not belongs(path):
            raise ValueError(f'{path}: expected only {folder_name} reviews')
        return path
    matches = []
    for path in sorted(raw.glob('*.jsonl')):
        if 'review' not in path.stem.lower():
            continue
        try:
            if belongs(path):
                matches.append(path)
        except (ValueError, KeyError, TypeError):
            continue
    if len(matches) != 1:
        raise ValueError(f'{split}: expected one root review file; found {matches}. Set REVIEW_FILES explicitly.')
    return matches[0]


def load_resources(raw, split=None, review_file=None):
    raw = Path(raw)
    if split not in (None, 'train', 'val'):
        raise ValueError(f'Unknown MC-OCR split: {split}')
    adapted = raw / 'adapted'
    if split is not None:
        adapted = adapted / split
        review_path = resolve_review_file(raw, split, review_file)
    else:
        review_path = raw / (review_file or 'reviews.jsonl')
    images = {}
    missing_adapted = []
    for row in jsonl(adapted / 'annotations.jsonl'):
        p = adapted / row['image']
        if not p.resolve().is_relative_to((adapted / 'images').resolve()):
            raise ValueError(f'Invalid adapted path: {p}')
        if p.stem in images:
            raise ValueError(f'Duplicate adapted stem: {p.stem}')
        if p.is_file():
            images[p.stem] = p
        else:
            missing_adapted.append(row['image'])
    reviews = {}
    for row in jsonl(review_path):
        stem = Path(row['image'].replace('\\', '/')).stem
        if stem not in images:
            continue
        if stem in reviews:
            raise ValueError(f'Duplicate review basename: {stem}')
        reviews[stem] = row
    paths = {'rotation_images': folder(raw, 'rotation_corrector', 'imgs'),
             'rotation_boxes': folder(raw, 'rotation_corrector', 'txt'),
             'kie_images': folder(raw, 'kie_data', 'images'),
             'kie_boxes': folder(raw, 'kie_data', 'boxes_and_transcripts'),
             'kie_rotation_images': folder(raw, 'rotation_corrector_kie', 'imgs'),
             'crops': folder(raw, 'text_recognition_mcocr_data')}
    indexes = {k: index(p, {'.txt', '.tsv'} if k.endswith('boxes') else IMAGE_EXTENSIONS)
               for k, p in paths.items()}
    crops = defaultdict(dict)
    conflicts = set()
    for manifest in ('text_recognition_train_data.txt', 'text_recognition_val_data.txt'):
        p = raw / manifest
        if not p.is_file():
            continue
        for line in p.read_text(encoding='utf-8-sig').splitlines():
            if '\t' not in line:
                continue
            filename, text = line.split('\t', 1)
            stem = Path(filename.replace('\\', '/')).stem
            parent, sep, number = stem.rpartition('_')
            if not sep or not number.isdigit() or parent not in images or not text.strip():
                continue
            if stem in crops[parent] and crops[parent][stem] != text:
                conflicts.add((parent, stem))
            crops[parent][stem] = text
    for parent, stem in conflicts:
        crops[parent].pop(stem, None)
    return {'raw': raw, 'split': split, 'adapted': adapted, 'review_path': review_path,
            'images': images, 'reviews': reviews, 'paths': paths,
            'indexes': indexes, 'manifests': crops, 'manifest_conflicts': len(conflicts),
            'missing_adapted': missing_adapted}


def inventory(resources):
    names = set(resources['images'])
    stats = {'available_adapted_images': len(names), 'matched_reviews': len(names & set(resources['reviews'])),
             'manifest_candidates': sum(map(len, resources['manifests'].values())),
             'manifest_crops_on_disk': sum(s in resources['indexes']['crops'] for d in resources['manifests'].values() for s in d),
             'conflicting_manifest_entries': resources['manifest_conflicts'],
             'missing_adapted_images': len(resources['missing_adapted'])}
    for k in ('rotation_images', 'rotation_boxes', 'kie_images', 'kie_boxes', 'kie_rotation_images'):
        stats[k] = len(names & set(resources['indexes'][k]))
    return stats


def pixels(path):
    # Coordinates are defined in the stored raster, not an EXIF-transposed version.
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def gray(im):
    return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)


def parse_polygons(path):
    out = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        nums = line.rstrip(',').split(',')
        if len(nums) != 8:
            raise ValueError(f'Expected eight coordinates: {path}')
        out.append(np.array([float(x) for x in nums], dtype=np.float32).reshape(4, 2))
    return out


def parse_kie(path):
    out = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        parts = line.split(',', 9)
        if len(parts) != 10 or ',' not in parts[-1]:
            raise ValueError(f'Invalid KIE record: {path}')
        text, category = parts[-1].rsplit(',', 1)
        out.append({'polygon': np.array([float(x) for x in parts[1:9]], dtype=np.float32).reshape(4, 2),
                    'text': text, 'category': category})
    return out


def valid_polygon(p, im):
    h, w = im.shape[:2]
    return (np.isfinite(p).all() and np.min(p) >= 0 and np.max(p[:, 0]) <= w
            and np.max(p[:, 1]) <= h and abs(cv2.contourArea(p)) >= 8)


def bbox(p):
    return np.array([*p.min(axis=0), *p.max(axis=0)], dtype=float)


def norm_box(p, im):
    h, w = im.shape[:2]
    return np.clip(np.rint(bbox(p) * [1000/w, 1000/h, 1000/w, 1000/h]), 0, 1000).astype(int).tolist()


def iou(a, b):
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(hi-lo, 0))
    return intersection / max(1e-9, np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection)


def alignment(source, target, allow_registration=True):
    """Return source→adapted homography only with strong pixel/feature evidence."""
    a, b = gray(source), gray(target)
    if a.shape == b.shape and np.mean(cv2.absdiff(a, b)) <= 2:
        # Same stored geometry, tolerating light recompression, not drawn overlays.
        if np.percentile(cv2.absdiff(a, b), 99) <= 12:
            return np.eye(3), 'same_raster'
    if not allow_registration:
        return None, 'different_raster'
    sift = cv2.SIFT_create(nfeatures=3500)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(db) < 2 or len(da) < 2:
        return None, 'insufficient_features'
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance < .72*n.distance]
    if len(good) < 16:
        return None, 'insufficient_matches'
    x = np.float32([ka[m.queryIdx].pt for m in good])
    y = np.float32([kb[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(x, y, cv2.RANSAC, 3)
    if H is None or mask is None or not np.isfinite(H).all():
        return None, 'homography_failed'
    accepted = mask.ravel().astype(bool)
    if accepted.sum() < 15 or accepted.mean() < .65:
        return None, 'weak_inliers'
    h, w = b.shape
    spread = np.ptp(y[accepted], axis=0)
    if min(spread / [w,h]) < .30:
        return None, 'localized_inliers'
    warped = cv2.warpPerspective(a, H, (w,h))
    coverage = cv2.warpPerspective(np.ones_like(a), H, (w,h), flags=cv2.INTER_NEAREST) > 0
    if coverage.mean() < .85 or np.mean(cv2.absdiff(warped,b)[coverage]) > 13:
        return None, 'pixel_alignment_failed'
    return H, 'registered'


def transformed(p, H):
    return cv2.perspectiveTransform(p.reshape(1,4,2), H).reshape(4,2)


def extract_crop(im, p):
    # Quadrilaterals in the dataset are ordered top-left, top-right, bottom-right, bottom-left.
    w = max(2, round(max(np.linalg.norm(p[1]-p[0]), np.linalg.norm(p[2]-p[3]))))
    h = max(2, round(max(np.linalg.norm(p[3]-p[0]), np.linalg.norm(p[2]-p[1]))))
    target = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return cv2.warpPerspective(gray(im), cv2.getPerspectiveTransform(p.astype(np.float32),target),(w,h))


def crop_similarity(a, b):
    if min(a.shape+b.shape) < 3:
        return -1.
    ratio = (a.shape[1]/a.shape[0])/(b.shape[1]/b.shape[0])
    if not .65 <= ratio <= 1.55:
        return -1.
    # Allow small crop-border differences, not arbitrary text similarity.
    ref = cv2.resize(a,(192,40)).astype(np.float32)
    candidate = cv2.resize(b,(192,40)).astype(np.float32)
    best = -1.
    for margin in (0, 2, 4):
        roi = candidate[margin:40-margin, margin:192-margin]
        if roi.std() < 5 or ref.std() < 5:
            continue
        score = cv2.matchTemplate(ref, roi, cv2.TM_CCOEFF_NORMED).max()
        best = max(best,float(score))
    return best


def reviewed_evidence(review):
    refs = []
    def add(text, concept, kind, label=None, role=None, group=None, column=None):
        if isinstance(text,str) and text.strip():
            refs.append({'text':text, 'concept':concept, 'kind':kind, 'label':label,
                         'role':role, 'group':group, 'column':column})
    def walk(nodes, prefix=''):
        for i,n in enumerate(nodes):
            if not isinstance(n,dict):
                continue
            loc = f'{prefix}/{i}'
            typ = n.get('type')
            if typ == 'field':
                if n.get('state') not in {'uncertain','absent'}:
                    add(n.get('label'),n.get('concept'),'label',role=n.get('role'),group=loc)
                    if n.get('state','present') == 'present':
                        add(n.get('value'),n.get('concept'),'value',n.get('label'),n.get('role'),loc)
            elif typ in {'header','footer','title'}:
                add(n.get('value'), typ, typ, group=loc)
                for part in n.get('parts',[]):
                    if isinstance(part,dict) and part.get('state','present') == 'present':
                        add(part.get('value'),part.get('concept') or typ,typ,role=part.get('role'),group=loc)
            elif typ == 'section':
                add(n.get('label') or n.get('title'),'section_title','section',group=loc)
                walk(n.get('children',n.get('nodes',[])),loc)
            elif typ == 'table':
                add(n.get('title'),n.get('concept'),'table_title',group=loc)
                cols=n.get('columns',[])
                for j,c in enumerate(cols):
                    if isinstance(c,dict):
                        add(c.get('label'),c.get('concept'),'column',group=loc,column=j)
                # Unknown cell-level state: do not treat null as a readable or absent cell.
                for k,row in enumerate(n.get('rows',[]) if n.get('state') not in {'unreadable','uncertain','absent'} else []):
                    if not isinstance(row,list) or len(row)!=len(cols):
                        continue
                    for j,(c,value) in enumerate(zip(cols,row)):
                        if isinstance(c,dict):
                            add(value,c.get('concept'),'cell',c.get('label'),group=f'{loc}/row/{k}',column=j)
    walk(review.get('nodes',[]))
    return refs


def corroborated(text, refs):
    """Exact or boundary-delimited fragment of reviewed content; not fuzzy OCR correction."""
    t=key(text)
    if not t:
        return False
    for ref in refs:
        v=key(ref['text'])
        if t==v:
            return True
        if len(t)>=5 and re.search(r'(?<![\w+\-])'+re.escape(t)+r'(?!\w)',v):
            return True
    return False


def query_ref(ref):
    return {k:v for k,v in {'concept':ref['concept'],'label':ref['label'],'role':ref['role']}.items() if v}


def make_annotations(im, regions, refs, max_grounding=12, max_layout=6, max_regional_ocr=8):
    """Only positive, localized evidence; no exhaustive detection or inferred negatives."""
    anns=[]
    def add(task, schema, target):
        anns.append({'task':task,'schema':schema,'ground_truth':target})
    by_text=defaultdict(list)
    ref_counts=Counter(key(r['text']) for r in refs if r['kind'] not in {'label','column'})
    for reg in regions:
        if reg.get('text'):
            by_text[key(reg['text'])].append(reg)
    matched=[]
    def row_distance(label, value):
        a,b=bbox(label['polygon']),bbox(value['polygon'])
        height=max(a[3]-a[1],b[3]-b[1],1)
        dy=abs((a[1]+a[3]-b[1]-b[3])/2)/height
        return dy if b[0]>=a[2]-height and dy<=.75 else float('inf')
    for ref in refs:
        candidates=by_text[key(ref['text'])]
        if not candidates:
            continue
        unique_value=ref['kind'] in {'label','column'} or ref_counts[key(ref['text'])]==1
        if len(candidates)==1 and unique_value:
            matched.append((ref,candidates[0]))
            continue
        # Disambiguate repeated scalar values with a unique, same-line label.
        # Do not use this rule for table headers or row cells.
        if ref['kind']!='value' or not ref['label']:
            continue
        labels=by_text[key(ref['label'])]
        if len(labels)!=1:
            continue
        same_row=[r for r in candidates if row_distance(labels[0],r)<float('inf')]
        if len(same_row)!=1:
            continue
        other_labels={x['label'] for x in refs if x is not ref and x['kind']=='value'
                      and key(x['text'])==key(ref['text']) and x['label']}
        if any(row_distance(l,same_row[0])<float('inf') for name in other_labels for l in by_text[key(name)]):
            continue
        matched.append((ref,same_row[0]))
    # Spatial order is deterministic; cap tasks to control auxiliary volume.
    for reg in sorted([r for r in regions if r.get('text')],key=lambda r:(r['bbox'][1],r['bbox'][0]))[:max_regional_ocr]:
        add('text_recognition',{'bbox':reg['bbox']},{'text':reg['text']})
    ground_count=0
    for text,regs in by_text.items():
        if ground_count>=max_grounding//2:
            break
        # A literal localization request targets an observed region, not all occurrences.
        if len(regs)==1 and len(text)>=4 and ref_counts[text]<=1:
            add('text_grounding',{'text':regs[0]['text'],'mode':'one_visible_occurrence'}, {'bbox':regs[0]['bbox']})
            ground_count+=1
    semantic_counts=Counter(compact(query_ref(r)) for r in refs if r['kind'] in {'value','header','footer','title'} and r['concept'])
    # Reserve a second budget for semantic queries; unique concept/role/label within review only.
    semantic=0
    for ref,reg in matched:
        q=query_ref(ref)
        if semantic>=max_grounding-max_grounding//2:
            break
        if ref['kind'] in {'value','header','title','footer'} and q and semantic_counts[compact(q)]==1:
            add('text_grounding',{'mode':'semantic_value',**q},{'bbox':reg['bbox']})
            semantic+=1
    groups=defaultdict(list)
    for ref,reg in matched:
        if ref['group']:
            groups[ref['group']].append((ref,reg))
    layout=0
    for group,items in groups.items():
        if layout>=max_layout:
            break
        labels=[(r,g) for r,g in items if r['kind']=='label']
        values=[(r,g) for r,g in items if r['kind']=='value']
        if len(labels)==len(values)==1:
            r,g=values[0]; lr,lg=labels[0]
            if g['bbox']!=lg['bbox'] and semantic_counts[compact(query_ref(r))]==1:
                add('layout_grounding',{'relation':'label_value','label_bbox':lg['bbox'],**query_ref(r)}, {'value_bbox':g['bbox']})
                layout+=1
        cells=[(r,g) for r,g in items if r['kind']=='cell' and r['concept']]
        if layout<max_layout and len(cells)>=2 and len({tuple(g['bbox']) for _,g in cells})==len(cells):
            r,g=cells[0]
            # Ask only for supported cell concepts anchored to this row; not a complete row prediction.
            others=[(x,y) for x,y in cells[1:] if x['concept']!=r['concept']]
            if others and len({x['concept'] for x,_ in others})==len(others):
                add('layout_grounding',{'relation':'same_row','anchor_bbox':g['bbox'],
                     'requested_concepts':[x['concept'] for x,_ in others]},
                     {'cells':[{'concept':x['concept'],'bbox':y['bbox']} for x,y in others]})
                layout+=1
    # Column relationships: choose only from explicitly matched cells in this table.
    table_cells=defaultdict(list)
    for r,g in matched:
        if r['kind']=='cell' and '/row/' in r['group']:
            table_cells[r['group'].split('/row/')[0]].append((r,g))
    for r,g in matched:
        if layout>=max_layout:
            break
        if r['kind']!='column' or not r['concept']:
            continue
        candidates=table_cells[r['group']]
        positives=[x['bbox'] for c,x in candidates if c['column']==r['column']]
        negatives=[x['bbox'] for c,x in candidates if c['column']!=r['column']]
        if len(positives)>=2 and negatives and not set(map(tuple,positives)) & set(map(tuple,negatives)):
            add('layout_grounding',{'relation':'same_column','heading_bbox':g['bbox'],
                 'candidate_bboxes':sorted(set(map(tuple,positives+negatives)),key=lambda box:(box[1],box[0]))},
                 {'cell_bboxes':positives})
            layout+=1
    return anns


def numeric_ambiguity(text, refs):
    # KIE may drop minus signs. If the review includes both magnitudes,
    # global text agreement is insufficient to trust the signed transcript.
    t=key(text)
    if not re.fullmatch(r'[+-]?\s*\d[\d., ]*',t):
        return False
    magnitude=t.lstrip('+- ').strip()
    return any(key(r['text']) in {'-'+magnitude,'- '+magnitude,'+'+magnitude} and key(r['text'])!=t for r in refs)


def process_document(resources, stem, use_registration=True,
                     min_crop_similarity=.78, crop_margin=.10, max_grounding=12, max_layout=6, max_regional_ocr=8):
    idx=resources['indexes']; image=resources['images'][stem]; im=pixels(image)
    refs=reviewed_evidence(resources['reviews'].get(stem,{}))
    stats=Counter(); regions=[]; proposals=defaultdict(list)
    rot=idx['rotation_images'].get(stem); coords=idx['rotation_boxes'].get(stem)
    if rot and coords:
        source=pixels(rot)
        H,status=alignment(source,im,use_registration)
        stats['rotation_'+status]+=1
        if H is not None:
            for p in parse_polygons(coords):
                if not valid_polygon(p,source):
                    stats['invalid_rotation_polygon']+=1
                    continue
                q=transformed(p,H)
                if valid_polygon(q,im):
                    box=norm_box(q,im)
                    if box[0]<box[2] and box[1]<box[3]:
                        regions.append({'polygon':q,'bbox':box})
                else:
                    stats['out_of_frame_polygon']+=1
    else:
        stats['rotation_missing']+=1
    stats['rotation_regions']=len(regions)
    # KIE coords must belong to the KIE image, never infer from filename or dimensions alone.
    kfile=idx['kie_boxes'].get(stem)
    if kfile and regions:
        krows=parse_kie(kfile)
        # KIE images are the declared reference; fallback only if that folder is absent for the file.
        kimage=idx['kie_images'].get(stem) or idx['kie_rotation_images'].get(stem)
        if kimage:
            source=pixels(kimage); H,status=alignment(source,im,use_registration)
            stats['kie_'+status]+=1
            if H is not None:
                for row in krows:
                    t=row['text']
                    if not t.strip() or not corroborated(t,refs) or not valid_polygon(row['polygon'],source):
                        continue
                    if numeric_ambiguity(t,refs):
                        stats['ambiguous_signed_kie_text']+=1
                        continue
                    p=transformed(row['polygon'],H)
                    if not valid_polygon(p,im):
                        continue
                    scores=sorted(((iou(bbox(p),bbox(r['polygon'])),i) for i,r in enumerate(regions)),reverse=True)
                    if scores and scores[0][0]>=.80 and (len(scores)==1 or scores[0][0]-scores[1][0]>=.15):
                        proposals[scores[0][1]].append((t,'kie_review_match'))
                        stats['kie_matches']+=1
        else:
            stats['kie_reference_missing']+=1
    rectified=[extract_crop(im,r['polygon']) for r in regions]
    for crop_stem,text in resources['manifests'].get(stem,{}).items():
        path=idx['crops'].get(crop_stem)
        if path is None:
            stats['missing_crop']+=1
            continue
        verified=corroborated(text,refs)
        if not verified:
            stats['uncorroborated_crop']+=1
            continue
        crop=gray(pixels(path))
        scores=sorted(((crop_similarity(crop,rect),i) for i,rect in enumerate(rectified)),reverse=True)
        match=bool(scores and scores[0][0]>=min_crop_similarity and (len(scores)==1 or scores[0][0]-scores[1][0]>=crop_margin))
        if match:
            proposals[scores[0][1]].append((text,'crop_review_match'))
            stats['crop_spatial_matches']+=1
        else:
            stats['crop_spatial_unresolved']+=1
    for i,items in proposals.items():
        # Different punctuation or text is a conflict, not a reason to choose the more convenient one.
        if len({normalized(t) for t,_ in items})!=1:
            stats['transcript_conflicts']+=1
            continue
        regions[i]['text']=items[0][0]
        regions[i]['evidence']=[source for _,source in items]
    stats['grounded_regions']=sum('text' in r for r in regions)
    anns=make_annotations(im,regions,refs,max_grounding,max_layout,max_regional_ocr)
    return {'image':image,'im':im,'regions':regions,'annotations':anns,'stats':dict(stats)}


def manual_regions(path, resources):
    """Optional manually verified region labels. Coordinates normalized relative to adapted image."""
    out=defaultdict(list)
    if not Path(path).is_file():
        return out
    for row in jsonl(path):
        name = row['image'].replace('\\', '/')
        parts = Path(name).parts
        split = resources.get('split')
        if split is not None and len(parts) >= 2 and parts[0] == 'adapted' and parts[1] in ('train', 'val') and parts[1] != split:
            continue
        stem=Path(name).stem
        if stem not in resources['images']:
            continue
        for reg in row['regions']:
            box=reg['bbox']
            if len(box)!=4 or not all(isinstance(v,int) and 0<=v<=1000 for v in box) or box[0]>=box[2] or box[1]>=box[3]:
                raise ValueError(f'Invalid manual bbox: {stem}: {box}')
            if 'relevance' in reg:
                if reg['relevance'] not in {'relevant','irrelevant'}:
                    raise ValueError(f'Invalid relevance: {reg}')
                out[stem].append({'task':'relevance_classification','schema':{'bbox':box},'ground_truth':{'relevance':reg['relevance']}})
            if 'visibility' in reg:
                if reg['visibility'] not in {'readable','partially_occluded','fully_occluded','unreadable','empty'}:
                    raise ValueError(f'Invalid visibility: {reg}')
                out[stem].append({'task':'occlusion_detection','schema':{'bbox':box},'ground_truth':{'visibility':reg['visibility']}})
    return out


def build(resources, output, region_reviews=None, **kwargs):
    output=Path(output)
    split = resources.get('split')
    expected = resources['raw'] / 'grounding'
    if split is not None:
        expected = expected / split
    if output.resolve() != expected.resolve():
        raise ValueError(f'Use {expected} as the dedicated output')
    output.mkdir(parents=True, exist_ok=True)
    default_manual = 'grounding_reviews.jsonl' if split is None else f'grounding_reviews_{split}.jsonl'
    manual=manual_regions(region_reviews or resources['raw']/default_manual,resources)
    tasks=Counter(); total=Counter(); diagnostics=[]; records=[]
    allowed={p.resolve() for p in resources['images'].values()}
    def emit(path,anns):
        if path.resolve() not in allowed or not path.resolve().is_relative_to((resources['adapted']/'images').resolve()):
            raise ValueError(f'Non-adapted training image: {path}')
        unique={compact(a):a for a in anns}
        if not unique:
            return
        image=Path(os.path.relpath(path,output)).as_posix()
        records.append({'image':image,'annotations':[{'id':i,**a} for i,a in enumerate(unique.values(),1)]})
        tasks.update(a['task'] for a in unique.values())
    for stem,image in resources['images'].items():
        parent=Path(os.path.relpath(image,resources['raw'])).as_posix()
        try:
            result=process_document(resources,stem,**kwargs)
        except (OSError,ValueError,cv2.error) as exc:
            diagnostics.append({'image':parent,'error':str(exc)})
            total['processing_errors']+=1
            emit(image,manual.get(stem,[]))
            continue
        total.update(result['stats'])
        diagnostics.append({'image':parent,**result['stats']})
        emit(image,result['annotations']+manual.get(stem,[]))
    if any(a['task']=='text_recognition' and not (a.get('schema') or {}).get('bbox')
           for r in records for a in r['annotations']):
        raise ValueError('Full-document recognition requires a region bbox')
    if len({r['image'] for r in records})!=len(records):
        raise ValueError('Duplicate output image paths')
    if not records and split is None:
        raise ValueError('No supported auxiliary targets; check inventory and alignment. Existing exports unchanged.')
    if not records and total['processing_errors']:
        raise ValueError(f'{split}: no targets and processing errors; existing exports unchanged.')
    # A split can legitimately have no matching auxiliary resources. Export an empty manifest.
    # Stage files before replacing existing exports. Do not alter source data or extraction annotations.
    with TemporaryDirectory(dir=output) as tmp:
        for name,rows in [('annotations.jsonl',records),('diagnostics.jsonl',diagnostics)]:
            p=Path(tmp)/name
            with p.open('w',encoding='utf8',newline='\n') as f:
                for row in rows:
                    f.write(compact(row)+'\n')
            p.replace(output/name)
    # The legacy crop-parent manifest is obsolete once all outputs are full receipts.
    (output/'parents.jsonl').unlink(missing_ok=True)
    return {'adapted_parents':len(resources['images']),'exported_parent_documents':len(records),
            'output_images':len(records),'task_counts':dict(tasks),'diagnostics':dict(total)}


def auxiliary_messages(record,image,include_target=True):
    task=record['task']; schema=json.loads(record['schema_json']) if record.get('schema_json') else None
    if task=='text_recognition' and not (schema or {}).get('bbox'):
        raise ValueError('Full-document recognition requires a region bbox; regenerate legacy grounding exports')
    prompts={
        'text_recognition':'Transcribe only the exact visible text in the specified region of the full document. Return {"text": "..."}. Do not correct spelling or infer hidden text.',
        'text_grounding':'Locate the requested visible text or semantic value. For one_visible_occurrence, return one matching visible occurrence; for semantic_value, use the concept, label and role to locate the value only. Return {"bbox": [x1,y1,x2,y2]}.',
        'layout_grounding':'For label_value, locate the value associated with the given label region; return {"value_bbox": [...]}. For same_row, use the anchor region and return only the requested cell concepts in the same logical row as {"cells": [{"concept": "...", "bbox": [...]}]}. For same_column, select only the candidate boxes belonging to the given heading and return {"cell_bboxes": [...]}.',
        'relevance_classification':'Is the specified region meaningful target-document content for extraction, rather than external advertising, watermarks or decorative noise? Return {"relevance": "relevant"} or {"relevance": "irrelevant"}.',
        'occlusion_detection':'Assess availability of the specified region. Return {"visibility": "readable"}, "partially_occluded", "fully_occluded", "unreadable", or "empty" using the same JSON key.'}
    user=prompts[task]+' Coordinates, when present, are [xmin,ymin,xmax,ymax] normalized to 0–1000 relative to this image.'
    if schema is not None:
        user+='\nRequest: '+compact(schema)
    result=[{'role':'system','content':'You are a document understanding assistant. Use only visual evidence. Return valid JSON only.'},
            {'role':'user','content':[{'type':'image','image':image},{'type':'text','text':user}]}]
    if include_target:
        result.append({'role':'assistant','content':record['ground_truth_json']})
    return result
