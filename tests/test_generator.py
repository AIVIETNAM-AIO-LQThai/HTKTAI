"""Independent fixture checks and a multi-family logical smoke test. Run with python tests/test_generator.py."""
import sys
import json
from pathlib import Path
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from data_generation.models import Document,Entity,Field,Label,Value,Table,Row,Column,Region,Decoration,Section,Computation,Request,from_dict
from data_generation.normalization import normalize_key,strict_loads
from data_generation.annotation import induction,guided,requests,arithmetic,retarget_requests,parse_money
from data_generation.knowledge import Knowledge
from data_generation.generation import Generator
from data_generation.counterfactuals import mutate
from data_generation.validation import validate_document,validate_annotation
from data_generation.dataset import splits_for
from data_generation.training import build_messages


def expect_error(fn):
    try: fn()
    except ValueError: return
    raise AssertionError('Expected ValueError')


def main():
    for label,key in [('SĐT','sdt'),('SDT','sdt'),('S.Đ.T','s_d_t'),('Đơn giá (VNĐ)','don_gia_vnd'),('  Họ và tên:  ','ho_va_ten'),('Địa chỉ / Address','dia_chi_address')]: assert normalize_key(label)==key
    expect_error(lambda:strict_loads('{"a":1,"a":2}')); expect_error(lambda:strict_loads('```json\n{}\n```')); expect_error(lambda:strict_loads('{"x":NaN}'))
    for text in ['95,000 đ','95.000 VNĐ','95 000 VND','95000','95,000 ₫']: assert parse_money(text)==95000
    expect_error(lambda:parse_money('95.25 đ'))
    k=Knowledge(ROOT/'resources'); cfg=json.loads((ROOT/'configs/generation.json').read_text()); gen=Generator(k,cfg)
    # Human-defined expected target independent of annotator implementation.
    e1=Entity('e1','person',['employee']); e2=Entity('e2','person',['employee'])
    table=Table('t','contact_directory',Label('Danh bạ'),[Column('c1','full_name',Label('Tên NV')),Column('c2','phone_number',Label('SDT')),Column('c3','note',Label('Ghi chú'))],[Row('r1','e1',{'c1':Value('present','Nguyễn Văn An'),'c2':Value('present','0900000001'),'c3':Value('present','Đã nchuyen')}),Row('r2','e2',{'c1':Value('present','Trần Minh Bình'),'c2':Value('present','0900000002'),'c3':Value('empty',None)})])
    d=Document('doc','base','employee_directory','human_resources','tabular','internal',1,[e1,e2],[Region('h','header_info',['CÔNG TY MẪU','Địa điểm mẫu']),Field('f','tax_code','e1',Label('MST'),Value('present','0012345678')),Region('title','document_title',['DANH BẠ NHÂN VIÊN']),table,Decoration('page','page_number','Trang 1/1')])
    expected={'header_info':'CÔNG TY MẪU Địa điểm mẫu','mst':'0012345678','document_title':'DANH BẠ NHÂN VIÊN','danh_ba':[{'ten_nv':'Nguyễn Văn An','sdt':'0900000001','ghi_chu':'Đã nchuyen'},{'ten_nv':'Trần Minh Bình','sdt':'0900000002','ghi_chu':None}]}
    validate_document(d,k); assert induction(d).target==expected; validate_annotation(d,induction(d)); assert from_dict(d.to_dict()).to_dict()==d.to_dict()
    req=Request('req','subset',{'danh_sach_lien_he':[{'ho_ten':'string | null','so_dien_thoai':'string | null'}],'email':'string | null'},[{'target_path':['danh_sach_lien_he'],'source_type':'table','source_ref':'t','column_bindings':{'ho_ten':'c1','so_dien_thoai':'c2'}},{'target_path':['email'],'source_type':'missing','source_ref':None,'concept_id':'email'}])
    assert guided(d,req).target=={'danh_sach_lien_he':[{'ho_ten':'Nguyễn Văn An','so_dien_thoai':'0900000001'},{'ho_ten':'Trần Minh Bình','so_dien_thoai':'0900000002'}],'email':None}; validate_annotation(d,guided(d,req),req)
    table.columns.reverse(); assert induction(d).target==expected; assert guided(d,req).target['danh_sach_lien_he'][1]['so_dien_thoai']=='0900000002'
    d.nodes.extend([Field('sdt1','phone_number','e1',Label('SĐT'),Value('present','01')),Field('sdt2','phone_number','e2',Label('SDT'),Value('present','02'))]); expect_error(lambda:validate_document(d,k)); expect_error(lambda:induction(d))
    blank=gen.generate(0,1,negative=True); assert induction(blank).target=={}; assert all(v is None for v in guided(blank,requests(blank,k,cfg,3)[0]).target.values())
    # Same visible abbreviation, different semantic sense.
    senses=next(x['senses'] for x in k.lexicon if x['surface']=='CK'); assert {'payment_method','discount','final_exam_grade'}<={x['concept_id'] for x in senses}
    # Scoped repeated labels with correct entity-role grounding.
    a=Field('a','phone_number','e1',Label('SĐT'),Value('present','001')); b=Field('b','phone_number','e2',Label('SĐT'),Value('empty',None)); scoped=Document('s','s','rental_contract','legal','scoped','formal',1,[e1,e2],[Section('sa',Label('Bên A'),'e1','lessor',[a]),Section('sb',Label('Bên B'),'e2','lessee',[b])]); assert induction(scoped).target=={'ben_a':{'sdt':'001'},'ben_b':{'sdt':None}}
    prompts=json.loads((ROOT/'configs/prompts.json').read_text())
    record={'task':'part1_schema_guided','schema_json':'{"sdt":"string | null"}','ground_truth_json':'{"sdt":"001"}','concept_id':'PRIVATE_PHONE_CONCEPT','sample_id':'PRIVATE_ID'}
    msgs=build_messages(record,'test.png',prompts); assert 'PRIVATE' not in json.dumps(msgs); assert msgs[-1]['content']==record['ground_truth_json']; assert len(build_messages(record,'test.png',prompts,False))==2
    # 300 independent canonical docs, no browser or model download.
    docs=[]; computed=set(); variants=0; errors=[]
    for i in range(300):
        family=k.families[i%len(k.families)]['family_id']; doc=gen.generate(i+1,8000+i,force_family=family,negative=False)
        validate_document(doc,k); validate_annotation(doc,induction(doc)); reqs=requests(doc,k,cfg,80000+i)
        for q in reqs: validate_annotation(doc,guided(doc,q),q)
        for c in doc.computations: computed.add(arithmetic(doc,c))
        try:
            variant=mutate(doc,k,90000+i)
            if variant:
                validate_document(variant,k); validate_annotation(variant,induction(variant))
                for q in retarget_requests(reqs,variant): validate_annotation(variant,guided(variant,q),q)
                variants+=1
        except ValueError as e: errors.append(str(e))
        docs.append(doc)
    assert computed=={True,False}; assignment=splits_for(docs,{**cfg,'splits':{'train':.8,'validation':.1,'test':.1},'holdout_families':[]}); assert len(assignment)==300 and set(assignment.values())=={'train','validation','test'}
    print(f'PASS: independent rulebook fixtures; 300/300 canonical documents; {variants} valid counterfactuals; {len(errors)} candidate counterfactual rejections.')
    if errors: print('Expected candidate rejection examples:',errors[:3])

if __name__=='__main__': main()
