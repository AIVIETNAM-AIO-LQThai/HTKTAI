"""Optional exact processor profiling. No heuristic token counts are reported as measured."""
import json
from pathlib import Path
from PIL import Image
from .training import build_messages

class TokenProfiler:
    def __init__(self,config,root):
        self.cfg=config; self.enabled=config['enabled']
        if self.enabled:
            from transformers import AutoProcessor
            self.processor=AutoProcessor.from_pretrained(config['model_id'],**config.get('processor_kwargs',{}))
            self.prompts=json.loads((root/config['prompts_file']).read_text(encoding='utf8'))
    def measure(self,record,image_path):
        if not self.enabled: return {'status':'not_measured','input':None,'target':None,'total':None,'image':None}
        p=self.processor
        msgs=build_messages(record,str(image_path),self.prompts,include_target=False)
        full=build_messages(record,str(image_path),self.prompts,include_target=True)
        prompt=p.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); target=p.apply_chat_template(full,tokenize=False,add_generation_prompt=False)
        image=Image.open(image_path).convert('RGB')
        a=p(text=[prompt],images=[image],return_tensors='pt')['input_ids'][0]; b=p(text=[target],images=[image],return_tensors='pt')['input_ids'][0]
        if a.tolist()!=b[:len(a)].tolist(): raise ValueError('Prompt not a prefix of training sequence; verify chat template and masking')
        n=len(b)-len(a); image_token=getattr(p,'image_token','<|image_pad|>'); image_id=p.tokenizer.convert_tokens_to_ids(image_token)
        return {'status':'measured','input':len(a),'target':n,'total':len(b),'image':int((b==image_id).sum()),'fits':len(b)<=self.cfg['max_sequence_length'] and n<=self.cfg['max_target_tokens']}
