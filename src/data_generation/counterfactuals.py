import copy
import random
from .models import Field,Table,Section,Value,walk
from .normalization import normalize_key,strip_accents
from .values import Values

def mutate(doc,knowledge,seed,force_mode=None,document_id=None):
    if doc.profile=='negative': return None
    r=random.Random(seed); clone=copy.deepcopy(doc); clone.document_id=document_id or f'doc_{seed:010d}'; clone.seed=seed
    fs=[n for n in walk(clone.nodes) if isinstance(n,Field) and n.concept_id!='total_amount']; tables=[n for n in walk(clone.nodes) if isinstance(n,Table)]; sections=[n for n in walk(clone.nodes) if isinstance(n,Section)]
    modes=['label','orthographic','empty','absent','column_order','section_order','role_swap','total_corruption','table_label','value_format']; r.shuffle(modes)
    if force_mode: modes=[force_mode]
    event=None
    for mode in modes:
        if mode in ('label','orthographic','empty','absent','value_format') and fs:
            field=r.choice(fs)
            if mode=='label':
                before=field.label.text
                siblings=next((s.children for s in sections if field in s.children),clone.nodes)
                forbidden=[normalize_key(x.label.text) for x in siblings if isinstance(x,Field)]
                field.label=knowledge.label(field.concept_id,r,clone.register,forbidden=forbidden)
                event={'type':mode,'source_ref':field.node_id,'before':before,'after':field.label.text}
            elif mode=='orthographic':
                before=field.label.text; after=strip_accents(before)
                if before==after: after=before.swapcase()
                if before==after: continue
                field.label.text=after; field.label.transforms.append('orthographic_variant'); event={'type':mode,'source_ref':field.node_id,'before':before,'after':after}
            elif mode=='value_format':
                money=[f for f in fs if f.value.state=='present' and knowledge.concepts[f.concept_id]['value_type']=='money']
                if not money: continue
                field=r.choice(money); before=field.value.display_value; raw=int(field.value.raw_value); after=f'{raw:,} VNĐ' if before!=f'{raw:,} VNĐ' else f'{raw} đ'
                field.value.display_value=after; event={'type':mode,'source_ref':field.node_id,'before':before,'after':after}
            elif field.value.state=='present':
                if mode=='empty': field.value=Value('empty',None,None,'dotted')
                else:
                    siblings=next((s.children for s in sections if field in s.children),clone.nodes)
                    if siblings is not clone.nodes and len(siblings)==1: continue
                    siblings.remove(field)
                event={'type':mode,'source_ref':field.node_id,'concept_id':field.concept_id,'before':field.label.text}
        elif mode=='column_order' and tables:
            t=r.choice(tables); before=[c.column_id for c in t.columns]; t.columns.reverse(); event={'type':mode,'source_ref':t.node_id,'before':before,'after':[c.column_id for c in t.columns]}
        elif mode=='table_label' and tables:
            t=tables[0]; fam=next(f for f in knowledge.families if f['family_id']==doc.family_id); choices=[x for x in fam['table']['titles'] if x!=t.title.text]
            if choices:
                before=t.title.text; t.title.text=r.choice(choices); event={'type':mode,'source_ref':t.node_id,'before':before,'after':t.title.text}
        elif mode=='section_order' and len(sections)>1:
            a,b=sections[:2]; i,j=clone.nodes.index(a),clone.nodes.index(b); clone.nodes[i],clone.nodes[j]=b,a; event={'type':mode,'source_ref':[a.node_id,b.node_id]}
        elif mode=='role_swap' and len(sections)>1:
            a,b=sections[:2]; pairs=[(x,y) for x in a.children for y in b.children if isinstance(x,Field) and isinstance(y,Field) and x.concept_id==y.concept_id and x.value.state==y.value.state=='present' and x.value.display_value!=y.value.display_value]
            if pairs:
                x,y=r.choice(pairs); x.value,y.value=y.value,x.value; event={'type':mode,'source_ref':[x.node_id,y.node_id],'concept_id':x.concept_id}
        elif mode=='total_corruption' and clone.computations:
            comp=clone.computations[0]; lookup={n.node_id:n for n in walk(clone.nodes)}; field=lookup[comp.left_node]; table=lookup[comp.table_node]; correct=sum(int(row.cells[comp.column_id].raw_value) for row in table.rows); raw=int(field.value.raw_value); new=correct+1000 if raw==correct else correct; field.value=Values(knowledge.pools,r).money(new); event={'type':mode,'source_ref':field.node_id,'before':raw,'after':new}
        if event: break
    if not event: return None
    entities={e.entity_id:e for e in clone.entities}
    for n in walk(clone.nodes):
        if isinstance(n,Field):
            attrs=entities[n.entity_ref].attributes
            if n.value.state=='present': attrs[n.concept_id]=n.value.raw_value
            else: attrs.pop(n.concept_id,None)
    if event['type']=='absent':
        original=next(n for n in walk(doc.nodes) if n.node_id==event['source_ref']); entities[original.entity_ref].attributes.pop(original.concept_id,None)
        scope=next((s.node_id for s in walk(doc.nodes) if isinstance(s,Section) and original in s.children),'root'); clone.metadata['absent_fields'].append({'concept_id':original.concept_id,'entity_ref':original.entity_ref,'scope':scope})
    clone.metadata['counterfactual']={'parent_document_id':doc.document_id,**event}; return clone
