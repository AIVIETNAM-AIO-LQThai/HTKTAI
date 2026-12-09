"""Run from the repository root: python -m tests.test_mcocr or python tests/test_mcocr.py."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_adapters.mcocr.parsing import parse, Segment
from src.data_adapters.mcocr.conversion import extract
from src.data_adapters.mcocr.annotation import guided_annotations, validate_guided, validate_induction
from src.data_adapters.mcocr.pipeline import build
from src.data_generation.training import read_images, read_records


def main():
    segments = [Segment('CỬA HÀNG MẪU','SELLER',(10,10,100,10)), Segment('ĐC: 12 Đường A','ADDRESS',(10,30,100,10)), Segment('Ngày: 05/12/2026 08:15','TIMESTAMP',(10,50,120,10)), Segment('Tổng tiền:','TOTAL_COST',(10,70,70,10)), Segment('95.000đ','TOTAL_COST',(100,70,50,10)), Segment('100.000','TOTAL_COST',(100,90,50,10))]
    fields, issues = extract(segments)
    assert fields['total_amount'] == '95.000đ' and fields['transaction_datetime'] == '05/12/2026 08:15' and not issues
    assert extract([Segment('Giờ vào: 09:00','TIMESTAMP',(0,0,100,10))])[0] == {}
    assert extract([Segment('Cộng tiền hàng','TOTAL_COST',(0,0,60,10)), Segment('95.000','TOTAL_COST',(100,0,40,10))])[0] == {}
    assert extract([Segment('Ngày: 05/12/2026','TIMESTAMP',(0,0,100,10))])[0] == {'transaction_date':'05/12/2026'}
    for ann in guided_annotations(fields, 3, 42): validate_guided(ann['schema'], ann['ground_truth'])
    validate_induction({'document_title':'HÓA ĐƠN','tel':None,'hang_hoa':[{'sl':'2'}]})
    with TemporaryDirectory() as tmp:
        raw = Path(tmp)/'raw'; images = raw/'train_images'/'train_images'; images.mkdir(parents=True)
        Image.new('RGB',(160,100),'white').save(images/'fixture.jpg')
        polygons = [{'category_id':15,'bbox':[0,0,100,10]}]
        row = {'img_id':'fixture.jpg','anno_texts':'CỬA HÀNG MẪU','anno_labels':'SELLER','anno_polygons':repr(polygons),'anno_num':1,'anno_image_quality':.8}
        with (raw/'mcocr_train_df.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
        assert len(parse(row))==1
        output=Path(tmp)/'adapted'; stats=build(raw,output,splits=(1,0,0)); assert stats['accepted_images']==1
        assert len(list(read_records(output,'train')))==3
        review=Path(tmp)/'reviews.jsonl'; review.write_text(json.dumps({'source_image_id':'fixture.jpg','verified':True,'fields':{'seller_name':'CỬA HÀNG MẪU'},'induction_complete':True,'induction':{'header_info':'CỬA HÀNG MẪU'}},ensure_ascii=False),encoding='utf-8')
        stats=build(raw,output,reviews=review,splits=(1,0,0),reviewed_only=True)
        assert stats['task_counts']['part2_schema_induction']==1 and len(list(read_images(output)))==1
        assert set(p.name for p in output.iterdir())=={'images','annotations.jsonl'}
        assert (images/'fixture.jpg').exists()
    print('MC-OCR tests passed')

if __name__=='__main__': main()
