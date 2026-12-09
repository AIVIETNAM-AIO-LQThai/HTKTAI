"""Deterministic, source-linked annotations for the two competition tasks."""
import re
import copy
import random
from .models import Field,Region,Section,Table,Decoration,Request,Annotation,walk
from .normalization import normalize_key,unique_object


def induction(doc):
    groundings=[]
    def record(path,ref,component='value'):
        groundings.append({'target_path':path,'source_ref':ref,'component':component})
    def visit(nodes,path):
        pairs=[]
        for n in nodes:
            if isinstance(n,Decoration): continue
            if isinstance(n,Field):
                k=normalize_key(n.label.text); pairs.append((k,n.value.display_value)); record(path+[k],n.node_id)
            elif isinstance(n,Region):
                k=n.region_type; pairs.append((k,' '.join(n.lines))); record(path+[k],n.node_id,'text')
            elif isinstance(n,Section):
                k=normalize_key(n.heading.text); pairs.append((k,visit(n.children,path+[k])))
            elif isinstance(n,Table):
                k=normalize_key(n.title.text); rows=[]
                for i,row in enumerate(n.rows):
                    cells=[]
                    for c in n.columns:
                        key=normalize_key(c.label.text); cells.append((key,row.cells[c.column_id].display_value))
                        record(path+[k,i,key],{'node_id':n.node_id,'row_id':row.row_id,'column_id':c.column_id})
                    rows.append(unique_object(cells))
                pairs.append((k,rows))
            else: raise ValueError(f'Unsupported node type: {type(n)}')
        return unique_object(pairs)
    return Annotation(visit(doc.nodes,[]),groundings)


def parse_money(text):
    """Only the generated VND integer formats are supported; reject ambiguous decimals."""
    if not isinstance(text,str): raise ValueError('Unreadable amount')
    digits=re.sub(r'\s*(?:VNĐ|VND|đ|₫)\s*$','',text).strip()
    if not re.fullmatch(r'(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,3}(?:\.\d{3})+|\d{1,3}(?: \d{3})+)',digits):
        raise ValueError(f'Unsupported amount: {text}')
    return int(re.sub(r'[,. ]','',digits))


def arithmetic(doc,comp):
    nodes={n.node_id:n for n in walk(doc.nodes)}
    field,table=nodes[comp.left_node],nodes[comp.table_node]
    if comp.operation!='equals_sum': raise ValueError('Unsupported computation')
    return parse_money(field.value.display_value)==sum(parse_money(row.cells[comp.column_id].display_value) for row in table.rows)


def requests(doc,knowledge,config,seed):
    r=random.Random(seed)
    fam=next((f for f in knowledge.families if f['family_id']==doc.family_id),None)
    result=[]
    visible={n.concept_id for n in walk(doc.nodes) if isinstance(n,Field)} | {c.concept_id for n in walk(doc.nodes) if isinstance(n,Table) for c in n.columns}
    for i in range(config['guided_schemas_per_image']):
        modes={k:v for k,v in config['schema_weights'].items() if k!='computed' or doc.computations}
        mode=r.choices(list(modes),list(modes.values()))[0] if fam else 'negative'
        # First request on computed documents explicitly checks the total.
        if doc.computations and i==0: mode='computed'
        bindings=[]; schema={}
        def add_fields(nodes,output,path):
            fields=[n for n in nodes if isinstance(n,Field)]
            if mode in ('subset','distractor','computed') and len(fields)>1:
                fields=r.sample(fields,r.randint(1,len(fields)))
            for f in fields:
                key=knowledge.alias(f.concept_id,r,output,normalize_key(f.label.text) if mode=='alias' else None)
                output[key]='string | null'
                bindings.append({'target_path':path+[key],'source_type':'field','source_ref':f.node_id,'concept_id':f.concept_id})
        if fam:
            add_fields(doc.nodes,schema,[])
            for n in doc.nodes:
                if isinstance(n,Section):
                    spec=next(s for s in fam['sections'] if s['role']==n.role)
                    aliases=[normalize_key(x) for x in spec['schema_aliases']]
                    key=r.choice([x for x in aliases if x not in schema]); sub={}; add_fields(n.children,sub,[key]); schema[key]=sub
                elif isinstance(n,Table):
                    key=r.choice([normalize_key(x) for x in fam['table']['schema_aliases'] if normalize_key(x) not in schema]); row_schema={}; cols={}
                    columns=n.columns if mode=='full' else r.sample(n.columns,r.randint(1,len(n.columns)))
                    for c in columns:
                        alias=knowledge.alias(c.concept_id,r,row_schema,normalize_key(c.label.text) if mode=='alias' else None)
                        row_schema[alias]='string | null'; cols[alias]=c.column_id
                    schema[key]=[row_schema]; bindings.append({'target_path':[key],'source_type':'table','source_ref':n.node_id,'column_bindings':cols})
            if mode=='distractor':
                missing=[c for c in fam['absent_candidates'] if c not in visible]
                missing += [a['concept_id'] for a in doc.metadata.get('absent_fields',[]) if a['scope']=='root' and a['concept_id'] not in visible]
                # Prefer a missing concept that contrasts with visible evidence, where family scope supports it.
                hard=set()
                for relation in knowledge.relationships:
                    if relation['relation']=='distinct_from':
                        a,b=relation['source'],relation['target']
                        if a in visible and b in missing: hard.add(b)
                        if b in visible and a in missing: hard.add(a)
                missing=list(dict.fromkeys(missing)); r.shuffle(missing); missing.sort(key=lambda c:c not in hard)
                for cid in missing[:2]:
                    key=knowledge.alias(cid,r,schema); schema[key]='string | null'; bindings.append({'target_path':[key],'source_type':'missing','source_ref':None,'concept_id':cid})
            if mode=='computed':
                comp=doc.computations[0]; key='is_total_valid'; schema[key]='boolean'; bindings.append({'target_path':[key],'source_type':'computation','source_ref':comp.computation_id})
        else:
            for cid in r.sample(['full_name','phone_number','email','record_id','total_amount','date'],r.randint(2,4)):
                key=knowledge.alias(cid,r,schema); schema[key]='string | null'; bindings.append({'target_path':[key],'source_type':'missing','source_ref':None,'concept_id':cid})
        result.append(Request(f'{doc.document_id}_req{i+1:02d}',mode,schema,bindings))
    return result


def retarget_requests(base_requests,doc):
    """Preserve requested schema across visual/lexical interventions, including removed scalar fields."""
    output=copy.deepcopy(base_requests)
    for i,req in enumerate(output): req.request_id=f'{doc.document_id}_req{i+1:02d}'
    return output


def guided(doc,request):
    nodes={n.node_id:n for n in walk(doc.nodes)}; comps={c.computation_id:c for c in doc.computations}; groundings=[]
    bound={tuple(b['target_path']):b for b in request.bindings}
    def build(schema,path):
        result={}
        for k,descriptor in schema.items():
            p=path+[k]; b=bound.get(tuple(p))
            if isinstance(descriptor,dict): result[k]=build(descriptor,p); continue
            if b is None: raise ValueError(f'Unbound request path {p}')
            typ=b['source_type']; ref=b['source_ref']
            if typ=='table':
                table=nodes[ref]; rows=[]
                for i,row in enumerate(table.rows):
                    cells={}
                    for alias,cid in b['column_bindings'].items():
                        cells[alias]=row.cells[cid].display_value
                        groundings.append({'target_path':p+[i,alias],'source_ref':{'node_id':ref,'row_id':row.row_id,'column_id':cid},'component':'value'})
                    rows.append(cells)
                result[k]=rows
            elif typ=='computation':
                result[k]=arithmetic(doc,comps[ref]); groundings.append({'target_path':p,'source_ref':ref,'component':'computation'})
            elif typ in ('field','missing'):
                source=nodes.get(ref); result[k]=source.value.display_value if source else None
                groundings.append({'target_path':p,'source_ref':ref if source else None,'component':'value' if source else 'missing','concept_id':b.get('concept_id')})
            else: raise ValueError(f'Unknown binding type {typ}')
        return result
    return Annotation(build(request.schema,[]),groundings)
