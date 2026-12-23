import argparse,json
from pathlib import Path
MODEL="Qwen/Qwen3.5-0.8B"
SYSTEM="Select tools for the request. Return only a JSON array of calls with name and arguments. Preserve argument types. If no available tool matches, return []."
def dump(x):return json.dumps(x,ensure_ascii=False,allow_nan=False)
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def prompt(tok,row,shots=()):
 m=[{"role":"system","content":SYSTEM}]
 for item in [*shots,row]:
  m.append({"role":"user","content":"Tools: "+dump(item["tools"])+"\nRequest: "+item["query"]})
  if item is not row:m.append({"role":"assistant","content":dump(item["answers"])})
 return tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False)
def parse(s):
 try:x=json.loads(s);dump(x)
 except (ValueError,RecursionError):return None
 return x if isinstance(x,list) and all(isinstance(c,dict) and isinstance(c.get("name"),str) and isinstance(c.get("arguments",{}),dict) for c in x) else None
def load(quant=False):
 import torch
 from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
 kw={"device_map":{"":0},"dtype":torch.float16 if quant else torch.float32}
 if quant:kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
 return AutoModelForCausalLM.from_pretrained(MODEL,**kw),AutoTokenizer.from_pretrained(MODEL)
def predict(adapter,inputs,output,shots=()):
 import torch
 from peft import PeftModel
 model,tok=load()
 if adapter!="none":model=PeftModel.from_pretrained(model,adapter)
 model.eval();p=Path(output);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
 with tmp.open('w',encoding='utf-8') as f,torch.inference_mode():
  for i,row in enumerate(inputs,1):
   x=tok(prompt(tok,row,shots),return_tensors='pt',add_special_tokens=False).to(model.device);y=model.generate(**x,do_sample=False,num_beams=1,max_new_tokens=384,pad_token_id=tok.pad_token_id)
   f.write(dump({'id':row['id'],'calls':parse(tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True))})+'\n')
   if i%25==0:print(f'{output}: {i}/{len(inputs)}',flush=True)
 tmp.replace(p)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('adapter','input','output'):p.add_argument('--'+k,required=True)
 a=p.parse_args();predict(a.adapter,rows(a.input),a.output)
