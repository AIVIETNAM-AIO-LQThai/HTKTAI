import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_adapters.mcocr.annotation import compile_review, load_aliases, validate_guided
from src.data_adapters.mcocr.pipeline import build
from src.data_generation.training import read_images, read_records


def main():
    nodes = [
        {'type':'header','parts':[{'concept':'seller_name','value':'MẪU'}]},
        {'type':'field','label':'SĐT','concept':'phone_number','value':None,'state':'unreadable'},
        {'type':'field','label':None,'concept':'customer_name','value':'An','state':'present'},
        {'type':'field','label':'Tổng cộng','concept':'total_amount','value':'001.000','state':'present'},
        {'type':'table','title':None,'concept':'product_table',
         'columns':[{'label':None,'concept':'product_name'},{'label':'SL','concept':'quantity'},{'label':'#','concept':'row_number'}],
         'rows':[['Sữa','02','1'],['Bánh',None,'2']]},
        {'type':'field','label':'KM','concept':'line_discount','value':'-100','state':'present','role':'product_row_1'},
        {'type':'section','title':'Thanh toán','nodes':[{'type':'field','label':'Tiền mặt','concept':'cash_payment','value':'001.000','state':'present'}]}
    ]
    review = {'image':'train_images/train_images/example.jpg','nodes':nodes,'issues':['Example only']}
    anns, diagnostics = compile_review(review, load_aliases())
    target = anns[0]['ground_truth']
    assert target == {'header_info':'MẪU','sdt':None,'tong_cong':'001.000',
                      'hang_hoa':[{'sl':'02','km':'-100'},{'sl':None,'km':None}],
                      'thanh_toan':{'tien_mat':'001.000'}}
    assert len(anns) == 3 and 'An' in json.dumps(anns[1]['ground_truth'],ensure_ascii=False)
    assert 'Sữa' in json.dumps(anns[1]['ground_truth'],ensure_ascii=False)
    for a in anns[1:]: validate_guided(a['schema'],a['ground_truth'])
    blank = {'image':'val_images/val_images/blank.jpg','nodes':[],'issues':[]}
    assert compile_review(blank,load_aliases())[0][0]['ground_truth'] == {}
    with TemporaryDirectory() as temp:
        raw = Path(temp)/'MC-OCR'
        for r in (review,blank):
            p = raw/r['image']; p.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(50,50),'white' if r is blank else 'gray').save(p)
        (raw/'reviews.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in (review,blank)),encoding='utf-8')
        output=raw/'adapted'; stats=build(raw,output)
        assert stats['accepted_images']==2
        assert len(list(read_records(output)))==6
        assert all(set(r)=={'image','annotations'} for r in read_images(output))
        assert set(p.name for p in output.iterdir())=={'images','annotations.jsonl'}
        assert build(raw,output)['accepted_images']==2
    print('MC-OCR tests passed')

if __name__=='__main__': main()
