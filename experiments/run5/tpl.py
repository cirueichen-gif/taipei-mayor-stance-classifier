import json,base64,zlib,random,numpy as np,torch,collections
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score
print=__import__('functools').partial(print,flush=True)
d=json.loads(zlib.decompress(base64.b64decode("@@DATA@@")))
print('ptt',len(d['ptt']),'syn',len(d['syn']),'dlg',len(d['dlg']),'gold',len(d['gold']))
def evaluate(m,tok,rows,ml):
    pr=[]
    with torch.no_grad():
        for i in range(0,len(rows),32):
            e=tok([x['t'] for x in rows[i:i+32]],truncation=True,max_length=ml,padding=True,return_tensors='pt').to('cuda')
            pr+=m(**e).logits.argmax(-1).tolist()
    Y=[x['y'] for x in rows]
    return dict(acc=accuracy_score(Y,pr),mf1=f1_score(Y,pr,average='macro'),kappa=cohen_kappa_score(Y,pr),pred_green=sum(pr),n=len(Y)),pr
def run(name,model,rows,seed,lr,bs):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    tok=AutoTokenizer.from_pretrained(model);m=AutoModelForSequenceClassification.from_pretrained(model,num_labels=2).cuda()
    X=[x['t'] for x in rows];y=[x['y'] for x in rows];E=4
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.01)
    idx=list(range(len(X)));steps=E*((len(X)+bs-1)//bs);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/(0.1*steps))*max(0,(steps-s)/steps))
    sc=torch.cuda.amp.GradScaler();m.train()
    for ep in range(E):
        random.shuffle(idx)
        for i in range(0,len(idx),bs):
            bi=idx[i:i+bs];e=tok([X[j] for j in bi],truncation=True,max_length=128,padding=True,return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.float16):
                loss=m(**e,labels=torch.tensor([y[j] for j in bi]).cuda()).loss
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);sc.step(opt);sc.update();sched.step();opt.zero_grad()
    m.eval()
    r1,p1=evaluate(m,tok,d['dlg'],128);r2,p2=evaluate(m,tok,d['gold'],256)
    r=dict(name=name,seed=seed,dlg=r1,gold=r2,dlg_pred=p1)
    print(json.dumps(r,ensure_ascii=False))
    if name=='FINAL':
        import os;os.makedirs('/content/final_model',exist_ok=True);m.save_pretrained('/content/final_model');tok.save_pretrained('/content/final_model')
    del m;torch.cuda.empty_cache();return r
M=[('bert-base','ckiplab/bert-base-chinese',2e-5,16),('macbert-base','hfl/chinese-macbert-base',2e-5,16),('roberta-large','hfl/chinese-roberta-wwm-ext-large',1e-5,16)]
R=[]
for n,mp,lr,bs in M:
    for s in (1,2,3):
        R.append(run(n+'_PTT+合成',mp,d['ptt']+d['syn'],s,lr,bs))
    R.append(run(n+'_只合成',mp,d['syn'],1,lr,bs))
json.dump(R,open('/content/results_run5.json','w'),ensure_ascii=False)
agg=collections.defaultdict(list)
for r in R: agg[r['name']].append(r)
print('=== SUMMARY ===')
for k,v in agg.items():
    f=lambda s,key:np.mean([x[s][key] for x in v])
    print('%-24s n=%d | 語意考卷 acc %.3f mF1 %.3f | 金標 acc %.3f mF1 %.3f κ %.3f'%(k,len(v),f('dlg','acc'),f('dlg','mf1'),f('gold','acc'),f('gold','mf1'),f('gold','kappa')))

run('FINAL','ckiplab/bert-base-chinese',d['ptt']+d['syn'],1,2e-5,16)
import shutil;shutil.make_archive('/content/final_model','zip','/content/final_model');print('SAVED')
