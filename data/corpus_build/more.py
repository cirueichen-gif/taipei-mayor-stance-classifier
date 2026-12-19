import json,re,sys,random
sys.stdout.reconfigure(encoding='utf8')
P='C:/Users/cirue/Desktop/期中報告_台北市長輿情_20261025/ptt_crawl/data/posts.jsonl'
posts=[json.loads(l) for l in open(P,encoding='utf8')]
bt={}
for p in posts: bt.setdefault(p.get('title',''),[]).append(p.get('content') or '')
used={json.loads(l)['id'] for l in open('corpus/ptt_200_ai.jsonl',encoding='utf8')}
usedtxt={json.loads(l)['text'] for l in open('corpus/ptt_clean.jsonl',encoding='utf8')}
c3=json.load(open('corpus/cand3.json',encoding='utf8'))
out=[];seen=set()
for i,r in enumerate(c3):
    cid='cand3-%d'%i
    if cid in used or r['title'].startswith(('[新聞]','Re: [新聞]','[轉錄]','[LIVE]')): continue
    frag=r['text'];hit=None
    for c in bt.get(r['title'],[]):
        if frag not in c: continue
        for para in re.split(r'\n\s*\n',c):
            if frag in para:
                j=re.sub(r'\s*\n\s*','',para)
                for s in re.findall(r'[^。！？!?]+[。！？!?」]*',j):
                    if frag[:8] in s: hit=s.strip();break
                break
        break
    if not hit or not (14<=len(hit)<=110) or hit in seen or hit in usedtxt: continue
    if re.search(r'http|※|◆|推 |噓 |→ ',hit): continue
    seen.add(hit);out.append({'id':cid,'title':r['title'],'text':hit})
random.Random(7).shuffle(out)
json.dump(out,open('corpus/more_pool.json','w',encoding='utf8'),ensure_ascii=False,indent=0)
print(len(out))
for k,r in enumerate(out[:220]): print(k,'|',r['title'][:16],'|',r['text'])
