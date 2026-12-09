import random
from .models import Document, Entity, Field, Region, Section, Table, Column, Row, Decoration, Value, Label, Computation
from .normalization import normalize_key
from .values import Values

class Generator:
    def __init__(self,knowledge,config): self.k,self.cfg=knowledge,config
    def generate(self,index,seed,force_family=None,negative=None):
        r=random.Random(seed); base=f'base_{index:06d}'; did=f'doc_{index:06d}'
        if negative is None: negative=r.random()<self.cfg['negative_probability']
        if negative: return Document(did,base,'negative','general','negative','neutral',seed,[],[],metadata={'negative':r.choice(['blank','texture'])})
        if force_family:
            fam=next(f for f in self.k.families if f['family_id']==force_family); profile=r.choice(fam['profiles'])
        else:
            ps,ws=zip(*self.cfg['profile_weights'].items()); profile=r.choices(ps,ws)[0]
            fam=r.choice([f for f in self.k.families if profile in f['profiles']])
        register=r.choice(['professional','internal','formal']) if fam['domain'] not in ('customer_service','human_resources') else r.choice(['professional','internal','internal'])
        doc=Document(did,base,fam['family_id'],fam['domain'],profile,register,seed,[],[],metadata={'absent_candidates':fam['absent_candidates'],'absent_fields':[]})
        v=Values(self.k.pools,r); n=0
        def uid(prefix):
            nonlocal n
            n+=1; return f'{prefix}_{n:03d}'
        def entity(kind,role):
            e=Entity(uid('entity'),kind,[role]); doc.entities.append(e); return e
        def state(value,required=False):
            if not required and r.random()<self.cfg['empty_probability']: return Value('empty',None,None,r.choice(['blank','dotted']))
            return value
        def fields(ids,e,scope):
            result=[]; keys=set()
            for pos,cid in enumerate(ids):
                required=pos==0
                if not required and r.random()<self.cfg['absent_probability']:
                    doc.metadata['absent_fields'].append({'concept_id':cid,'entity_ref':e.entity_id,'scope':scope}); continue
                label=self.k.label(cid,r,register,forbidden=keys); keys.add(normalize_key(label.text))
                value=state(v.for_concept(cid,self.k),required)
                prior={f.concept_id:f.value for f in result if f.value.state=='present'}
                if value.state=='present':
                    if cid=='gross_weight' and 'net_weight' in prior:
                        raw=int(prior['net_weight'].raw_value)+r.randint(1,10); value=Value('present',f'{raw} kg',raw)
                    e.attributes[cid]=value.raw_value
                result.append(Field(uid('field'),cid,e.entity_id,label,value))
            return result
        if profile=='mixed' or r.random()<.35: doc.nodes.append(Region(uid('region'),'header_info',[r.choice(self.k.pools['organization']),'Đơn vị mô phỏng – tài liệu mẫu']))
        doc.nodes.append(Region(uid('region'),'document_title',[r.choice(fam['titles'])]))
        root=entity('record','document_subject'); doc.nodes.extend(fields(fam['root_fields'],root,'root'))
        for s in fam['sections']:
            e=entity(s['entity_type'],s['role']); doc.relationships.append({'source':e.entity_id,'relation':'has_document_role','target':root.entity_id,'role':s['role']})
            node=Section(uid('section'),Label(r.choice(s['headings'])),e.entity_id,s['role'],[])
            node.children=fields(s['fields'],e,node.node_id); doc.nodes.append(node)
        if fam['table']:
            spec=fam['table']; table=Table(uid('table'),'contact_directory' if fam['family_id']=='employee_directory' else 'record_collection',Label(r.choice(spec['titles'])),[],[])
            keys=set()
            for cid in spec['columns']:
                label=self.k.label(cid,r,register,'table_column',keys); keys.add(normalize_key(label.text)); table.columns.append(Column(uid('col'),cid,label))
            row_count=r.randint(2,self.cfg['max_rows']); unique_kinds={'product_name':'product','service_name':'service','subject':'subject','lab_test':'lab_test'}
            unique={cid:r.sample(self.k.pools[k],min(row_count,len(self.k.pools[k]))) for cid,k in unique_kinds.items() if cid in spec['columns']}
            for i in range(row_count):
                e=entity(spec['entity_type'],'employee' if fam['family_id'] in ('employee_directory','payroll') else 'table_member'); doc.relationships.append({'source':e.entity_id,'relation':'member_of','target':table.node_id})
                cells={}; by_concept={}
                for j,c in enumerate(table.columns):
                    cid=c.concept_id; value=v.for_concept(cid,self.k)
                    if cid in unique and i<len(unique[cid]):
                        text=unique[cid][i]; value=Value('present',text,text)
                    if cid=='amount' and {'quantity','unit_price'}<=by_concept.keys(): value=v.money(int(by_concept['quantity'].raw_value)*int(by_concept['unit_price'].raw_value))
                    if cid=='gross_income' and 'base_salary' in by_concept and by_concept['base_salary'].state=='present': value=v.money(int(by_concept['base_salary'].raw_value)+r.randint(1,100)*1000)
                    if cid=='lab_unit' and 'lab_test' in by_concept:
                        text={'Glucose':'mmol/L','Hemoglobin':'g/L','Creatinine':'µmol/L','Natri':'mmol/L','Kali':'mmol/L'}[by_concept['lab_test'].display_value]; value=Value('present',text,text)
                    value=state(value,j==0 or cid in ('employee_id','lab_test','lab_unit') or fam['computed_total'] and cid in ('quantity','unit_price','amount'))
                    cells[c.column_id]=value; by_concept[cid]=value
                    if value.state=='present': e.attributes[cid]=value.raw_value
                table.rows.append(Row(uid('row'),e.entity_id,cells))
            doc.nodes.append(table)
            if fam['computed_total']:
                col=next(c for c in table.columns if c.concept_id=='amount'); total=sum(int(row.cells[col.column_id].raw_value) for row in table.rows)
                shown=total if r.random()<.5 else total+r.choice([-1000,1000,5000])
                field=Field(uid('field'),'total_amount',root.entity_id,self.k.label('total_amount',r,register),v.money(shown)); doc.nodes.append(field); root.attributes['total_amount']=shown
                doc.computations.append(Computation(uid('calc'),field.node_id,table.node_id,col.column_id))
        if profile=='mixed' or r.random()<.30: doc.nodes.append(Region(uid('region'),'footer_note',[r.choice(['Vui lòng lưu tài liệu để đối chiếu.','Chỉ sử dụng thông tin cho mục đích công việc.','Bổ sung thông tin khi có thay đổi.'])]))
        if r.random()<.5: doc.nodes.append(Decoration(uid('decoration'),'page_number','Trang 1/1'))
        if r.random()<.15: doc.nodes.append(Decoration(uid('decoration'),'greeting','Cảm ơn quý khách!'))
        return doc
