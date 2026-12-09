from datetime import date,timedelta
from .models import Value
from .normalization import strip_accents

class Values:
    def __init__(self,pools,rng): self.pools,self.rng=pools,rng
    def money(self,raw=None):
        r=self.rng
        raw=raw if raw is not None else r.randint(2,800)*1000
        digits=f'{raw:,}'.replace(',',r.choice([',','.',' ','']))
        return Value('present',digits+r.choice([' đ',' VNĐ',' VND',' ₫','']),raw)
    def make(self,kind):
        r,p=self.rng,self.pools
        if kind=='money': return self.money()
        if kind=='person_name':
            raw=' '.join(r.choice(p[k]) for k in ('last','middle','first'))
            return Value('present',r.choice([raw,raw,raw.upper(),strip_accents(raw)]),raw)
        if kind=='phone':
            raw='09'+f'{r.randrange(100000000):08d}'
            return Value('present',r.choice([raw,raw[:3]+' '+raw[3:6]+' '+raw[6:],'+84 '+raw[1:]]),raw)
        if kind=='email': text=f'nv{r.randrange(10000):04d}@example.invalid'
        elif kind=='address': text=f'{r.randint(1,199)} {r.choice(p["address_street"])}, {r.choice(p["address_area"])}'
        elif kind in ('date','date_future','date_past'):
            d={'date':date(2025,1,1),'date_future':date(2027,1,1),'date_past':date(1980,1,1)}[kind]+timedelta(days=r.randrange(600 if kind!='date_past' else 9000))
            return Value('present',r.choice([d.strftime('%d/%m/%Y'),d.strftime('%d-%m-%Y'),f'ngày {d.day} tháng {d.month} năm {d.year}']),d.isoformat())
        elif kind in ('tax','account'):
            n=10 if kind=='tax' else 12; text=f'{r.randrange(10**n):0{n}d}'
        elif kind.endswith('_id'):
            prefixes={'employee':'NV','customer':'KH','record':'HS','invoice':'HD','order':'DH','receipt':'PT','contract':'HĐ','product':'SP','student':'HS','patient':'BN','waybill':'VD','batch':'LO','equipment':'TB','room':'P','vehicle':'XE','policy':'BH','meter':'CT','support':'YC'}
            text=prefixes[kind[:-3]]+r.choice(['','-','/'])+f'{r.randrange(100000):05d}'
        elif kind=='quantity':
            raw=r.randint(1,30); return Value('present',r.choice([str(raw),f'{raw:03d}']),raw)
        elif kind=='small_int': text=str(r.randint(1,5))
        elif kind=='grade': text=f'{r.randint(40,100)/10:.1f}'.replace('.',r.choice(['.',',']))
        elif kind=='percentage': text=f'{r.choice([5,10,12,15,20,25])}%'
        elif kind=='time':
            h,m=r.randint(7,19),r.choice([0,15,30,45]); text=r.choice([f'{h:02d}:{m:02d}',f'{h}h{m:02d}',f'{h} giờ {m:02d} phút'])
        elif kind=='class': text=f'{r.randint(6,12)}A{r.randint(1,5)}'
        elif kind=='weight':
            raw=r.randint(10,250); return Value('present',f'{raw} kg',raw)
        elif kind=='area': text=f'{r.randint(10,500)} m²'
        elif kind=='dosage': text=f'{r.randint(1,10)} kg/ha'
        elif kind=='consumption': text=f'{r.randint(20,500)} kWh'
        elif kind=='lab_result': text=f'{r.uniform(2,12):.2f}'
        elif kind in p: text=r.choice(p[kind])
        else: raise ValueError(f'No value generator: {kind}')
        return Value('present',text,text)
    def for_concept(self,cid,knowledge): return self.make(knowledge.concepts[cid]['value_type'])
