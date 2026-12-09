import json
import random
from collections import Counter,defaultdict
from pathlib import Path
from .normalization import compact
from .models import Field,Table,Section,Region,walk


def jsonl(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for row in rows: f.write(compact(row)+'\n')


def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def splits_for(documents,config):
    # Whole base groups are assigned before rendering and expansion. Optional family holdout goes to test.
    groups=defaultdict(list); held=set(config['holdout_families']); result={}
    for doc in documents:
        if doc.family_id in held: result[doc.base_doc_id]='test'
        else: groups[doc.profile].append(doc.base_doc_id)
    r=random.Random(config['seed']+7123); names=list(config['splits']); ratios=list(config['splits'].values())
    for profile,ids in sorted(groups.items()):
        ids=list(dict.fromkeys(ids)); r.shuffle(ids)
        counts=[int(len(ids)*v) for v in ratios]; remainder=len(ids)-sum(counts)
        order=sorted(range(len(counts)),key=lambda i:len(ids)*ratios[i]-counts[i],reverse=True)
        for i in order[:remainder]: counts[i]+=1
        pos=0
        for name,count in zip(names,counts):
            for base in ids[pos:pos+count]: result[base]=name
            pos+=count
    return result


def difficulty(doc):
    nodes=list(walk(doc.nodes)); fields=sum(isinstance(n,Field) for n in nodes); sections=sum(isinstance(n,Section) for n in nodes); tables=[n for n in nodes if isinstance(n,Table)]
    return {'field_count':fields,'section_count':sections,'table_count':len(tables),'table_rows':sum(len(t.rows) for t in tables),'table_cells':sum(len(t.rows)*len(t.columns) for t in tables),'max_table_columns':max((len(t.columns) for t in tables),default=0)}


def coverage(documents,manifest):
    counts=defaultdict(Counter)
    for d in documents:
        counts['family'][d.family_id]+=1; counts['domain'][d.domain]+=1; counts['profile'][d.profile]+=1; counts['register'][d.register]+=1
        if 'counterfactual' in d.metadata: counts['intervention'][d.metadata['counterfactual']['type']]+=1
        for n in walk(d.nodes):
            if isinstance(n,Field):
                counts['concept'][n.concept_id]+=1; counts['concept_by_expression'][f'{n.concept_id} | {n.label.text}']+=1; counts['field_state'][n.value.state]+=1
                for t in n.label.transforms: counts['orthography'][t]+=1
            elif isinstance(n,Table):
                counts['table_title'][n.title.text]+=1
                for c in n.columns:
                    counts['concept'][c.concept_id]+=1; counts['concept_by_expression'][f'{c.concept_id} | {c.label.text}']+=1
                    for row in n.rows: counts['field_state'][row.cells[c.column_id].state]+=1
            elif isinstance(n,Region): counts['reserved_region'][n.region_type]+=1
        counts['field_state']['absent']+=len(d.metadata.get('absent_fields',[]))
    for m in manifest:
        counts['task'][m['task']]+=1; counts['split'][m['split']]+=1; counts['template_family'][m['template_family']]+=1; counts['schema_mode'][m['schema_mode']]+=1
    return {k:dict(v) for k,v in counts.items()}
