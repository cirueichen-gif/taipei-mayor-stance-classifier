import json,base64,zlib,re
D='C:/Users/cirue/Desktop/期中報告_台北市長輿情_20261025/ptt_crawl/'
posts=[json.loads(l) for l in open(D+'data/posts.jsonl',encoding='utf-8')]
pm={}
for p in posts: pm.setdefault((p['title'],p['author']),p['content']); pm.setdefault(p['title'],p['content'])
def clean(s):
    s=re.sub(r'https?://\S+','',s or '');s=s.split('\n--\n')[0];return re.sub(r'\n{2,}','\n',s).strip()
b=[json.loads(l) for l in open(D+'data/binary_labels.jsonl',encoding='utf-8')]
h=json.load(open(D+'pilot/human_100_ternary.json',encoding='utf-8'))
pf={x['pid']:x for x in json.load(open(D+'pilot/pilot_final.json',encoding='utf-8'))}
gold=[{'title':pf[k]['title'],'body':clean(pf[k]['text']),'label':v} for k,v in h.items() if v in('綠','藍')]
gt={g['title'] for g in gold}
real=[{'title':x['title'],'body':clean(pm.get((x['title'],x['author']),pm.get(x['title'],''))),'label':x['label']} for x in b if x['title'] not in gt]
syn=[{'title':'','body':x['text'],'label':x['label']} for x in map(json.loads,open('ds600/taipei_mayor_stance_synthetic_600.jsonl',encoding='utf-8'))]
print(len(real),len(gold),sum(1 for r in real if r['body']))
blob=base64.b64encode(zlib.compress(json.dumps({'real':real,'gold':gold,'syn':syn},ensure_ascii=False).encode())).decode()
src=open('run2/train_tpl.py',encoding='utf-8').read().replace('@@DATA@@',blob)
open('run2/colab_gold.py','w',encoding='utf-8').write(src)
