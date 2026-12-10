from .models import Field,Region,Section,Table,Decoration,walk
from .annotation import arithmetic
from .normalization import normalize_key,strict_loads,compact

RESERVED={'document_title','header_info','footer_note'}

def validate_document(doc,knowledge):
    ids=set(); entity_ids={e.entity_id for e in doc.entities}
    if len(entity_ids)!=len(doc.entities): raise ValueError('Duplicate entity IDs')
    def identifier(i):
        if i in ids: raise ValueError(f'Duplicate node identifier: {i}')
        ids.add(i)
    def value(v):
        if v.state=='present' and (not isinstance(v.display_value,str) or not v.display_value.strip()): raise ValueError('Present value must be a nonempty string')
        if v.state=='empty' and v.display_value is not None: raise ValueError('Empty value must be null')
        if v.state not in ('present','empty'): raise ValueError('Unsupported state')
    def check(nodes,depth=0):
        keys=set()
        for n in nodes:
            identifier(n.node_id)
            if isinstance(n,Decoration): continue
            if isinstance(n,Region):
                key=n.region_type
                if depth or key not in RESERVED or not n.lines or not all(x.strip() for x in n.lines): raise ValueError('Invalid reserved region')
            elif isinstance(n,Field):
                key=normalize_key(n.label.text); value(n.value)
                if n.entity_ref not in entity_ids or n.concept_id not in knowledge.concepts: raise ValueError('Invalid field reference')
            elif isinstance(n,Section):
                key=normalize_key(n.heading.text)
                if n.entity_ref not in entity_ids or not n.children: raise ValueError('Invalid section')
                check(n.children,depth+1)
            elif isinstance(n,Table):
                key=normalize_key(n.title.text); cols=set(); ckeys=set()
                if not n.columns or not n.rows: raise ValueError('Empty table unsupported')
                for c in n.columns:
                    identifier(c.column_id); cols.add(c.column_id); ck=normalize_key(c.label.text)
                    if not ck or ck in ckeys: raise ValueError('Duplicate normalized table column')
                    ckeys.add(ck)
                for row in n.rows:
                    identifier(row.row_id)
                    if set(row.cells)!=cols or row.entity_ref not in entity_ids: raise ValueError('Invalid row')
                    for v in row.cells.values(): value(v)
            else: raise ValueError('Unsupported node')
            if not key or key in keys or (not isinstance(n,Region) and key in RESERVED): raise ValueError(f'Empty, duplicate or reserved key: {key}')
            keys.add(key)
    if doc.profile=='negative' and doc.nodes: raise ValueError('Negative document contains content')
    check(doc.nodes)
    for comp in doc.computations: arithmetic(doc,comp)
    return True


def leaves(obj,path=()):
    if isinstance(obj,dict):
        for k,v in obj.items(): yield from leaves(v,path+(k,))
    elif isinstance(obj,list):
        for i,v in enumerate(obj): yield from leaves(v,path+(i,))
    else: yield path,obj


def validate_annotation(doc,ann,request=None,evidence=None):
    strict_loads(compact(ann.target)); nodes={n.node_id:n for n in walk(doc.nodes)}; comps={c.computation_id:c for c in doc.computations}
    actual=dict(leaves(ann.target)); grounded={}
    hidden={(e['node_id'], e.get('row_id'), e.get('column_id')) for e in (evidence or [])
            if e['component']=='value' and e['visibility'] in ('partially_occluded','fully_occluded','unreadable')}
    for g in ann.groundings:
        p=tuple(g['target_path']); ref=g['source_ref']; typ=g['component']
        if p in grounded: raise ValueError('Duplicate grounding')
        if typ=='missing': expected=None
        elif typ=='computation': expected=arithmetic(doc,comps[ref])
        elif isinstance(ref,dict):
            table=nodes[ref['node_id']]; row=next(r for r in table.rows if r.row_id==ref['row_id']); expected=row.cells[ref['column_id']].display_value
        elif typ=='text': expected=' '.join(nodes[ref].lines)
        else: expected=nodes[ref].value.display_value
        if typ=='value' and ref is not None:
            k=(ref['node_id'],ref['row_id'],ref['column_id']) if isinstance(ref,dict) else (ref,None,None)
            if k in hidden: expected=None
        if p not in actual or type(actual[p]) is not type(expected) or actual[p]!=expected: raise ValueError(f'Grounding mismatch at {p}')
        grounded[p]=expected
    if actual!=grounded: raise ValueError('Incomplete grounding')
    def shape(s,t):
        if set(s)!=set(t): raise ValueError('Requested key mismatch')
        for k,v in s.items():
            x=t[k]
            if isinstance(v,dict):
                if not isinstance(x,dict): raise ValueError('Object expected')
                shape(v,x)
            elif isinstance(v,list):
                if not isinstance(x,list): raise ValueError('Array expected')
                for row in x: shape(v[0],row)
            elif v=='boolean':
                if type(x) is not bool: raise ValueError('Boolean expected')
            elif not isinstance(x,str) and not (x is None and 'null' in v): raise ValueError('String or allowed null expected')
    if request: shape(request.schema,ann.target)
    elif any(v is not None and not isinstance(v,str) for v in actual.values()): raise ValueError('Induction leaves must be strings/null')
    return True
