import random
import shutil
from pathlib import Path
from itertools import groupby
from PIL import Image,ImageFilter
from jinja2 import Environment,FileSystemLoader,select_autoescape
from playwright.sync_api import sync_playwright
from .models import Field,Region,Section,Table,walk

class Renderer:
    def __init__(self,templates,config):
        self.cfg=config; self.env=Environment(loader=FileSystemLoader(templates),autoescape=select_autoescape(['html']))
    def __enter__(self):
        self.play=sync_playwright().start()
        executable=self.cfg.get('chromium_executable') or shutil.which('chromium') or shutil.which('chromium-browser')
        opts={'headless':True,'args':['--no-sandbox']}
        if executable: opts['executable_path']=executable
        try: self.browser=self.play.chromium.launch(**opts)
        except Exception:
            self.play.stop(); raise
        self.page=self.browser.new_page(viewport={'width':1200,'height':1800},device_scale_factor=1)
        return self
    def __exit__(self,*args): self.browser.close(); self.play.stop()
    def render(self,doc,output,seed,image_id):
        r=random.Random(seed); style=r.choice(['paper','digital','compact','ledger']); width=r.choice(self.cfg['widths']); font=r.choice(self.cfg['fonts']); size=r.choice([15,16,17,18]); bg=r.choice(['#ffffff','#fdfbf5','#f5f8fc']); negative=doc.profile=='negative'
        accent={'paper':'#303030','digital':'#184774','compact':'#202020','ledger':'#315d45'}[style]
        spec={'image_id':image_id,'document_id':doc.document_id,'seed':seed,'template_family':style,'width':width,'font':font,'font_size':size,'background':bg,'padding':r.choice([16,24,30]),'title_alignment':r.choice(['left','center']),'accent':accent,'label_fraction':r.choice([36,44,50]),'label_weight':r.choice(['normal','bold']),'border':r.choice(['1px solid #aab0b5','1px solid #d2d6da']),'th_background':r.choice(['#e9eef3','#eeeeee','#f2f1e6']),'stripe':r.choice(['transparent','#f5f5f5']),'grid':style in ('compact','digital'),'side_by_side':r.random()<.5,'delimiter':r.choice([':',' :','']),'negative':negative,'negative_height':r.choice([180,300,420])}
        # A trailing colon is visual punctuation, not part of the semantic label.
        groups=[{'kind':kind,'nodes':list(nodes)} for kind,nodes in groupby(doc.nodes,key=lambda n:'fields' if isinstance(n,Field) else 'sections' if isinstance(n,Section) else 'other')]
        html=self.env.get_template('document.html').render(**spec,groups=groups)
        self.page.set_content(html); self.page.evaluate('document.fonts.ready')
        evidence=self.page.locator('[data-ref]').evaluate_all('els => els.map(e => {const r=e.getBoundingClientRect(), d=e.dataset; return {node_id:d.ref,component:d.component,row_id:d.row||null,column_id:d.column||null,state:d.state||null,text:e.innerText,bbox:[Math.floor(r.left),Math.floor(r.top),Math.ceil(r.right),Math.ceil(r.bottom)],overflow:e.scrollWidth>e.clientWidth+2};})')
        bbox=self.page.locator('#document').bounding_box(); w,h=round(bbox['width']),round(bbox['height'])
        expected={}
        for n in walk(doc.nodes):
            if isinstance(n,Field): expected[(n.node_id,'label',None,None)]=n.label.text+spec['delimiter']; expected[(n.node_id,'value',None,None)]=n.value.display_value or ('................' if n.value.empty_style=='dotted' else '')
            elif isinstance(n,Region): expected[(n.node_id,'text',None,None)]=' '.join(n.lines)
            elif isinstance(n,Section): expected[(n.node_id,'heading',None,None)]=n.heading.text
            elif isinstance(n,Table):
                expected[(n.node_id,'title',None,None)]=n.title.text
                for c in n.columns: expected[(n.node_id,'column',None,c.column_id)]=c.label.text
                for row in n.rows:
                    for c in n.columns:
                        v=row.cells[c.column_id]; expected[(n.node_id,'value',row.row_id,c.column_id)]=v.display_value or ('................' if v.empty_style=='dotted' else '')
        observed={}
        for e in evidence:
            key=(e['node_id'],e['component'],e['row_id'],e['column_id']); x1,y1,x2,y2=e['bbox']
            if key in observed or min(x1,y1)<0 or x2>w+1 or y2>h+1 or e['overflow'] or (x2<=x1 or y2<=y1) and e['state']!='empty': raise ValueError(f'Invalid rendering geometry {key}: {e}')
            observed[key]=' '.join(e['text'].split()); e['visibility']='empty' if e['state']=='empty' else 'visible'; del e['overflow']
        if observed!={k:' '.join(v.split()) for k,v in expected.items()}: raise ValueError('Rendered DOM text does not match canonical source')
        output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); self.page.locator('#document').screenshot(path=str(output))
        augmentation='none'
        if negative and doc.metadata.get('negative')=='texture':
            # Texture deliberately contains no encoded text, unlike arbitrary extreme blurring.
            im=Image.new('RGB',(w,h)); im.putdata([(v,v,v) for v in (r.randint(224,252) for _ in range(w*h))]); im=im.filter(ImageFilter.GaussianBlur(2)); im.save(output); augmentation='negative_texture'
        elif not negative and r.random()<self.cfg['mild_augmentation_probability']:
            # Preserve coordinates and use only mild blur; do not crop or erase any text.
            im=Image.open(output).convert('RGB'); im=im.filter(ImageFilter.GaussianBlur(.35)); im.save(output); augmentation='mild_blur'
        spec['augmentation']=augmentation; spec['height']=h
        return {'image_id':image_id,'document_id':doc.document_id,'width':w,'height':h,'render_spec':spec,'evidence':evidence}
