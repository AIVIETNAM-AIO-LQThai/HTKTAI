"""Spatial supervision on final full-document pixels only."""
import copy
import random
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
from .models import Field, Region, Section, Table, walk
from .normalization import compact


def key(e):
    return (e['node_id'], e['component'], e.get('row_id'), e.get('column_id'))


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def augment(doc, path, evidence, config, seed):
    """Only controlled, non-overlapping distractors and value occlusions.
    Keep labels and arithmetic operands visible; never infer readability from blur.
    """
    r = random.Random(seed)
    im = Image.open(path).convert('RGB')
    w, h = im.size
    interventions = []
    protected = {c.left_node for c in doc.computations} | {c.table_node for c in doc.computations}
    if doc.profile != 'negative' and r.random() < config.get('occlusion_probability', 0):
        candidates = [e for e in evidence if e['component'] == 'value' and e['visibility'] == 'visible'
                      and e['node_id'] not in protected and e['text'].strip()]
        r.shuffle(candidates)
        for e in candidates:
            x1, y1, x2, y2 = e['bbox']
            if x2-x1 < 24 or y2-y1 < 10:
                continue
            partial = len(e['text']) >= 6 and len(e.get('line_bboxes',[])) == 1 and r.random() < .5
            left = (x1+x2)//2 if partial else max(0,x1-2)
            mask = [left, max(0,y1-2), min(w,x2+2), min(h,y2+2)]
            if any(other is not e and overlaps(mask, other['bbox']) for other in evidence):
                continue
            ImageDraw.Draw(im).rectangle((mask[0],mask[1],mask[2]-1,mask[3]-1), fill=r.choice(['#a6a6a6','#d6bc83','#b7c9d2']))
            e['visibility'] = 'partially_occluded' if partial else 'fully_occluded'
            interventions.append({'type':e['visibility'],'source':list(key(e)),'bbox':mask})
            break
    if doc.profile != 'negative' and r.random() < config.get('distractor_probability', 0):
        # A surrounding screenshot/ad panel: no overlap with the document itself.
        top, bottom, margin = r.choice([56,76,96]), r.choice([44,60]), r.choice([12,24,36])
        canvas = Image.new('RGB',(w+2*margin,h+top+bottom),r.choice(['#e7e9ec','#e6e0d6','#dce6ef']))
        canvas.paste(im,(margin,top)); im = canvas
        for e in evidence:
            for name in ('bbox','element_bbox'):
                if name in e:
                    a,b,c,d=e[name]; e[name]=[a+margin,b+top,c+margin,d+top]
            e['line_bboxes']=[[a+margin,b+top,c+margin,d+top] for a,b,c,d in e.get('line_bboxes',[])]
        for item in interventions:
            a,b,c,d=item['bbox']; item['bbox']=[a+margin,b+top,c+margin,d+top]
        draw=ImageDraw.Draw(im); font=ImageFont.load_default(size=19)
        for i,(text,y) in enumerate([(r.choice(['SHOP ONLINE | SALE 50%','Sponsored | HOT DEAL','NEWS FEED | PROMOTION']),12),
                                      (r.choice(['www.example.com','Shared via social media','CAMERA SAMPLE']),top+h+10)]):
            x=margin+6; draw.text((x,y),text,font=font,fill='#52606d')
            box=list(draw.textbbox((x,y),text,font=font))
            evidence.append({'node_id':f'distractor_{i}','component':'decoration','row_id':None,'column_id':None,
                             'text':text,'bbox':box,'line_bboxes':[box],'visibility':'visible','relevance':'irrelevant'})
        interventions.append({'type':'surrounding_noise','document_bbox':[margin,top,margin+w,top+h]})
    if doc.profile!='negative' and r.random()<config.get('watermark_probability',0):
        # Small external-source attribution on free paper, never covering a glyph or value slot.
        draw=ImageDraw.Draw(im); font=ImageFont.load_default(size=15)
        text=r.choice(['Downloaded: example.com','Screenshot | sample site','Via example.com'])
        ww,hh=im.size
        for x,y in [(ww-225,5),(ww-225,hh-22),(10,hh-22),(10,5)]:
            if x<0 or y<0: continue
            b=list(draw.textbbox((x,y),text,font=font))
            if b[2]>ww or b[3]>hh or any(overlaps(b,e['bbox']) for e in evidence): continue
            draw.text((x,y),text,font=font,fill='#68727c')
            evidence.append({'node_id':'external_watermark','component':'decoration','row_id':None,'column_id':None,
                             'text':text,'bbox':b,'line_bboxes':[b],'visibility':'visible','relevance':'irrelevant'})
            interventions.append({'type':'external_watermark','bbox':b}); break
    if interventions:
        im.save(path)
    return im.size, interventions


def visible_target(ann, evidence):
    """Mask extraction leaves, preserving the requested shape and identifiable labels."""
    by_key = {key(e):e for e in evidence}
    result = copy.deepcopy(ann)
    for g in result.groundings:
        ref=g['source_ref']
        if ref is None or g['component'] != 'value':
            continue
        if isinstance(ref,dict):
            k=(ref['node_id'],'value',ref['row_id'],ref['column_id'])
        else:
            k=(ref,'value',None,None)
        e=by_key.get(k)
        if e and e['visibility'] in ('partially_occluded','fully_occluded','unreadable'):
            parent=result.target
            for part in g['target_path'][:-1]: parent=parent[part]
            parent[g['target_path'][-1]]=None
            g['visibility']=e['visibility']
    return result


def normalized(box,w,h):
    x1,y1,x2,y2=box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f'Invalid final-image bbox {box} for {(w,h)}')
    a,b,c,d=[round(v*1000/s) for v,s in zip(box,(w,h,w,h))]
    return [min(a,999),min(b,999),max(c,min(a,999)+1),max(d,min(b,999)+1)]


def generate_auxiliary(doc, result, config, seed):
    r=random.Random(seed); evidence=result['evidence']; w,h=result['width'],result['height']
    nodes={n.node_id:n for n in walk(doc.nodes)}
    regions={key(e):e for e in evidence}
    roles={e.entity_id:e.roles[0] for e in doc.entities if e.roles}
    def box(e): return normalized(e['bbox'],w,h)
    def readable(e): return e['visibility']=='visible' and bool(e['text'].strip())
    def relevant(e): return e.get('relevance','relevant')=='relevant'
    good=[e for e in evidence if readable(e) and relevant(e)]
    candidates={t:[] for t in ('text_recognition','text_grounding','layout_grounding','relevance_classification','occlusion_detection')}
    def add(t,s,g): candidates[t].append({'task':t,'schema':s,'ground_truth':g})
    def layout(relation,s,g): add('layout_grounding',{'relation':relation,**s},g)
    # OCR is region-conditioned, not a separate crop input. Dotted blanks are not values.
    for e in good:
        text=e['text'].strip()
        add('text_recognition',{'bbox':box(e)},{'text':text})
        add('text_grounding',{'text':text,'mode':'one_visible_occurrence'},{'bbox':box(e)})
        n=nodes.get(e['node_id'])
        if isinstance(n,Field) and e['component']=='value':
            s={'mode':'semantic_value','concept':n.concept_id,'label':n.label.text}
            if n.entity_ref in roles: s['role']=roles[n.entity_ref]
            add('text_grounding',s,{'bbox':box(e)})
            label=regions.get((n.node_id,'label',None,None))
            if label and readable(label): layout('label_value',{'label_bbox':box(label),'concept':n.concept_id,'label':n.label.text},{'value_bbox':box(e)})
        lines=e.get('line_bboxes',[])
        if e['component']=='value' and len(lines)>1:
            boxes=[normalized(b,w,h) for b in lines]
            distractors=[box(other) for other in good if other is not e and not overlaps(other['bbox'],e['bbox'])]
            options=boxes[1:]+r.sample(distractors,min(3,len(distractors))); r.shuffle(options)
            if distractors: layout('multiline_value',{'anchor_bbox':boxes[0],'candidate_bboxes':options},{'line_bboxes':boxes})
            layout('reading_order',{'candidate_bboxes':r.sample(boxes,len(boxes))},{'ordered_bboxes':boxes})
    for n in nodes.values():
        if isinstance(n,Table):
            cells=[e for e in good if e['node_id']==n.node_id and e['component']=='value']
            columns={c.column_id:c.concept_id for c in n.columns}
            for row in n.rows:
                group=[e for e in cells if e['row_id']==row.row_id]
                if len(group)>1:
                    anchor=group[0]; others=group[1:]
                    layout('same_row',{'anchor_bbox':box(anchor),'requested_concepts':[columns[e['column_id']] for e in others]},
                           {'cells':[{'concept':columns[e['column_id']],'bbox':box(e)} for e in others]})
            for c in n.columns:
                heading=regions.get((n.node_id,'column',None,c.column_id))
                positives=sorted([e for e in cells if e['column_id']==c.column_id],key=lambda e:(e['bbox'][1],e['bbox'][0]))
                negatives=[e for e in cells if e['column_id']!=c.column_id]
                if heading and readable(heading) and positives and negatives:
                    sample=positives+r.sample(negatives,min(len(negatives),len(positives)+2)); r.shuffle(sample)
                    layout('same_column',{'heading_bbox':box(heading),'candidate_bboxes':[box(e) for e in sample]}, {'cell_bboxes':[box(e) for e in positives]})
            title=regions.get((n.node_id,'title',None,None))
            membership('table_membership',title,cells,[e for e in good if e['node_id']!=n.node_id],box,layout,r)
        elif isinstance(n,Section):
            ids={c.node_id for c in walk(n.children)}
            members=[e for e in good if e['node_id'] in ids]
            membership('section_membership',regions.get((n.node_id,'heading',None,None)),members,[e for e in good if e['node_id'] not in ids|{n.node_id}],box,layout,r)
    for e in evidence:
        if readable(e): add('relevance_classification',{'bbox':box(e)},{'relevance':e.get('relevance','relevant')})
        if e['component']=='value' and relevant(e):
            v='readable' if e['visibility']=='visible' else e['visibility']
            add('occlusion_detection',{'bbox':box(e)},{'visibility':v})
    # Stratified round-robin retains minority types instead of losing them to random sampling.
    result_rows=[]
    for task,rows in candidates.items():
        groups={}; seen=set(); conflicts=set(); seen_targets={}
        for a in rows:
            signature=compact(a['schema']); target=compact(a['ground_truth'])
            if signature in seen:
                # Literal grounding explicitly allows one occurrence. Other ambiguous requests are dropped.
                if a['schema'].get('mode')!='one_visible_occurrence' and seen_targets[signature]!=target: conflicts.add(signature)
                continue
            seen.add(signature); seen_targets[signature]=target
            group=a['schema'].get('relation',a['schema'].get('mode',next(iter(a['ground_truth'].values())) if task in ('relevance_classification','occlusion_detection') else 'ocr'))
            groups.setdefault(group,[]).append(a)
        for g in groups.values():
            g[:]=[a for a in g if compact(a['schema']) not in conflicts]; r.shuffle(g)
        order=list(groups); r.shuffle(order)
        limit=config.get(task,0)
        while limit>0 and any(groups.values()):
            for g in order:
                if limit and groups[g]: result_rows.append(groups[g].pop()); limit-=1
    return result_rows


def membership(relation, heading, positives, negatives, box, layout, r):
    if not heading or heading['visibility']!='visible' or not positives or not negatives: return
    positives=sorted(r.sample(positives,min(6,len(positives))),key=lambda e:(e['bbox'][1],e['bbox'][0]))
    sample=positives+r.sample(negatives,min(len(negatives),len(positives))); r.shuffle(sample)
    layout(relation,{'heading_bbox':box(heading),'candidate_bboxes':[box(e) for e in sample]}, {'member_bboxes':[box(e) for e in positives]})
