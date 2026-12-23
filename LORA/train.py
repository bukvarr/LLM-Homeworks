"""Length-bucketed LoRA training with answer-token-only vocabulary projection."""
import argparse,math,random,time
from pathlib import Path
from predict import dump,load,prompt,rows
CONFIGS={"lora8":(8,16,"attention",False),"lora16":(16,32,"attention",False),"lora16_all":(16,32,"all-linear",False),"qlora16":(16,32,"all-linear",True)}
ATTENTION=["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","in_proj_z","in_proj_a","in_proj_b","out_proj"]
SEED=603;MICRO_TOKENS=768;BUCKET_SIZE=16;MAX_SEQUENCE=1536
def make_examples(data):
 rng=random.Random(SEED);out=[]
 for r in data:
  out.append(r)
  if r["answers"] and rng.random()<.25:
   names={c["name"] for c in r["answers"]};other=[t for t in r["tools"] if t["name"] not in names]
   if other:out.append({**r,"id":r["id"]+"_neg","tools":other,"answers":[]})
 return out
def encode(tok,r):
 p=tok(prompt(tok,r),add_special_tokens=False)["input_ids"];a=tok(dump(r["answers"]),add_special_tokens=False)["input_ids"]+[tok.eos_token_id];ids=p+a
 return {"ids":ids,"predictor_positions":list(range(len(p)-1,len(ids)-1)),"targets":a,"length":len(ids)}
def make_updates(encoded):
 rng=random.Random(SEED);ordered=list(encoded);rng.shuffle(ordered);ordered.sort(key=lambda x:x["length"]);buckets=[ordered[i:i+BUCKET_SIZE] for i in range(0,len(ordered),BUCKET_SIZE)];rng.shuffle(buckets);updates=[]
 for bucket in buckets:
  parts=[];end=len(bucket)
  while end:
   size=max(1,MICRO_TOKENS//(((bucket[end-1]["length"]+7)//8)*8));begin=max(0,end-size);parts.append(bucket[begin:end]);end=begin
  updates.append(parts)
 return updates
def collate_part(part,pad_id,device):
 import torch
 width=max(x["length"] for x in part);width=((width+7)//8)*8;ids=[];positions=[];targets=[]
 for i,x in enumerate(part):
  ids.append(x["ids"]+[pad_id]*(width-x["length"]));positions.extend(i*width+p for p in x["predictor_positions"]);targets.extend(x["targets"])
 return torch.tensor(ids,device=device),torch.tensor(positions,device=device),torch.tensor(targets,device=device)
def train(name,output,limit=0,max_steps=-1):
 import torch
 import torch.nn.functional as F
 from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
 rank,alpha,target,quant=CONFIGS[name];torch.manual_seed(SEED);random.seed(SEED);model,tok=load(quant);model.config.use_cache=False
 if quant:model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
 model=get_peft_model(model,LoraConfig(r=rank,lora_alpha=alpha,lora_dropout=0.,target_modules=ATTENTION if target=="attention" else "all-linear",task_type="CAUSAL_LM",bias="none"));model.train();model.config.use_cache=False;model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False});model.enable_input_require_grads()
 data=rows("data/train.jsonl");random.Random(SEED).shuffle(data);data=make_examples(data[:limit] if limit else data);encoded=[x for x in (encode(tok,r) for r in data) if x["length"]<=MAX_SEQUENCE];updates=make_updates(encoded)
 params=[p for p in model.parameters() if p.requires_grad];count=sum(p.numel() for p in params);optimizer=torch.optim.AdamW(params,lr=1.5e-4,weight_decay=.01,fused=True);scaler=torch.amp.GradScaler("cuda",init_scale=128)
 warm=max(1,round(.05*len(updates)))
 if max_steps>0:
  updates=sorted(updates,key=lambda parts:max(x['length'] for part in parts for x in part),reverse=True)[:max_steps];warm=min(warm,len(updates))
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter();history=[]
 print(f"[{name}] examples={len(encoded)} updates={len(updates)} token_budget={MICRO_TOKENS} max_sequence={MAX_SEQUENCE} checkpointing=True scaler=128",flush=True)
 initial={n:p.detach().float().clone() for n,p in model.named_parameters() if p.requires_grad} if max_steps>0 else {}
 for step,parts in enumerate(updates,1):
  progress=(step-warm)/max(1,len(updates)-warm);factor=step/warm if step<=warm else .55+.45*math.cos(math.pi*progress);lr=1.5e-4*factor
  for g in optimizer.param_groups:g["lr"]=lr
  n_targets=sum(len(x["targets"]) for part in parts for x in part);optimizer.zero_grad(set_to_none=True);loss_total=0.
  for part in parts:
   ids,pos,targets=collate_part(part,tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,model.device)
   with torch.autocast("cuda",dtype=torch.float16):
    # LoRA modules are installed inside this backbone, so this path uses adapted projections.
    base=model.get_base_model();hidden=base.model(input_ids=ids,use_cache=False).last_hidden_state;selected=hidden.reshape(-1,hidden.shape[-1]).index_select(0,pos);logits=base.lm_head(selected);loss_sum=F.cross_entropy(logits.float(),targets,reduction="sum");loss=loss_sum/n_targets
   scaler.scale(loss).backward();loss_total+=float(loss_sum.detach());del ids,pos,targets,hidden,selected,logits,loss_sum,loss
  scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(params,1.);old=scaler.get_scale();scaler.step(optimizer);scaler.update();skipped=scaler.get_scale()<old;value=loss_total/n_targets
  if not math.isfinite(value) or not math.isfinite(float(norm)):raise FloatingPointError(f"nonfinite at update {step}")
  history.append({"step":step,"loss":value,"lr":lr,"grad_norm":float(norm),"skipped":skipped})
  if step==1 or step%5==0 or step==len(updates):print(f"[{name}] {step}/{len(updates)} loss={value:.4f} grad={float(norm):.3g} skipped={skipped} allocated={torch.cuda.memory_allocated()/2**30:.2f}GiB reserved={torch.cuda.memory_reserved()/2**30:.2f}GiB {time.perf_counter()-started:.1f}s",flush=True)
 torch.cuda.synchronize();minutes=(time.perf_counter()-started)/60;peak=torch.cuda.max_memory_allocated()/2**30
 if initial:
  params_now=dict(model.named_parameters());finite=all(torch.isfinite(params_now[n]).all().item() for n in initial);changed=any(not torch.equal(initial[n],params_now[n].detach().float()) for n in initial)
  print(f"[{name}] smoke check finite={finite} changed={changed} skipped={sum(x['skipped'] for x in history)}",flush=True)
  if not finite or not changed or any(x["skipped"] for x in history):raise RuntimeError("smoke failed: nonfinite, skipped, or unchanged LoRA update")
 out=Path(output);out.mkdir(parents=True,exist_ok=True);model.save_pretrained(out,safe_serialization=True,save_embedding_layers=False)
 stats=dict(name=name,trainable_params=count,train_minutes=minutes,peak_memory_gb=peak,steps=len(updates),training_rows=len(encoded),gpu=torch.cuda.get_device_name(0),precision="fp16 GradScaler init_scale=128",loss="answer-token-only",micro_tokens=MICRO_TOKENS,skipped_updates=sum(x["skipped"] for x in history),history=history);(out/"stats.json").write_text(dump(stats));print(f"[{name}] saved {minutes:.2f} min, peak {peak:.2f} GiB, skipped={stats['skipped_updates']}",flush=True);return stats
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--variant",choices=CONFIGS,required=True);p.add_argument("--output",required=True);p.add_argument("--limit",type=int,default=0);p.add_argument("--max-steps",type=int,default=-1);a=p.parse_args();train(a.variant,a.output,a.limit,a.max_steps)
