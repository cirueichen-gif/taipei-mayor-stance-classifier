import json,base64,zlib,random,numpy as np,torch,sys
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score
print=__import__('functools').partial(print,flush=True)
d=json.loads(zlib.decompress(base64.b64decode("@@DATA@@")))
L={'藍':0,'綠':1}
def bal(rows,seed):
    r=random.Random(seed);g=[x for x in rows if x['label']=='綠'];b=[x for x in rows if x['label']=='藍']
    n=min(len(g),len(b));return r.sample(g,n)+r.sample(b,n)
def txt(x,mode): return x['title'] if mode=='title' else (x['title']+'[SEP]'+x['body'])
gold=d['gold'];Y=[L[x['label']] for x in gold]
print('gold',len(gold),'綠',Y.count(1),'藍',Y.count(0),'| real',len(d['real']))
def run(name,model,rows,mode,seed):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    tok=AutoTokenizer.from_pretrained(model);m=AutoModelForSequenceClassification.from_pretrained(model,num_labels=2).cuda()
    ml=64 if mode=='title' else 256
    X=[txt(x,mode) for x in rows];y=[L[x['label']] for x in rows]
    opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=0.01)
    idx=list(range(len(X)));steps=3*((len(X)+15)//16);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/(0.1*steps))*max(0,(steps-s)/steps))
    m.train()
    for ep in range(3):
        random.shuffle(idx)
        for i in range(0,len(idx),16):
            bi=idx[i:i+16];e=tok([X[j] for j in bi],truncation=True,max_length=ml,padding=True,return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.float16):
                loss=m(**e,labels=torch.tensor([y[j] for j in bi]).cuda()).loss
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();sched.step();opt.zero_grad()
    m.eval();pr=[]
    with torch.no_grad():
        for i in range(0,len(gold),32):
            e=tok([txt(x,mode) for x in gold[i:i+32]],truncation=True,max_length=ml,padding=True,return_tensors='pt').to('cuda')
            pr+=m(**e).logits.argmax(-1).tolist()
    r=dict(name=name,seed=seed,acc=accuracy_score(Y,pr),mf1=f1_score(Y,pr,average='macro'),kappa=cohen_kappa_score(Y,pr),pred_green=sum(pr))
    print(json.dumps(r,ensure_ascii=False));del m;torch.cuda.empty_cache();return r
R=[]
B='ckiplab/bert-base-chinese'
for s in (1,2,3):
    rb=bal(d['real'],s)
    R.append(run('平衡_標題',B,rb,'title',s))
    R.append(run('平衡_標題+內文',B,rb,'body',s))
    R.append(run('平衡_標題+內文+合成',B,rb+d['syn'],'body',s))
    R.append(run('不平衡_標題+內文',B,d['real'],'body',s))
R.append(run('MacBERT_平衡_標題+內文','hfl/chinese-macbert-base',bal(d['real'],1),'body',1))
import collections
agg=collections.defaultdict(list)
for r in R: agg[r['name']].append(r)
print('=== SUMMARY (mean over seeds) ===')
for k,v in agg.items(): print(k,'n=%d'%len(v),'acc %.3f mF1 %.3f κ %.3f 猜綠 %.1f/%d'%(np.mean([x['acc'] for x in v]),np.mean([x['mf1'] for x in v]),np.mean([x['kappa'] for x in v]),np.mean([x['pred_green'] for x in v]),len(gold)))
