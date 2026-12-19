import json,re,sys
sys.stdout.reconfigure(encoding='utf8')
P='C:/Users/cirue/Desktop/期中報告_台北市長輿情_20261025/ptt_crawl/data/posts.jsonl'
posts=[json.loads(l) for l in open(P,encoding='utf8')]
rows=[json.loads(l) for l in open('corpus/ptt_200_ai.jsonl',encoding='utf8')]
out=[]
for r in rows:
    frag=r['text']; hit=None
    for p in posts:
        c=p.get('content') or ''
        if p.get('title','')!=r['title'] or frag not in c: continue
        # find the paragraph: join wrapped lines (blank line = paragraph break)
        paras=re.split(r'\n\s*\n',c)
        for para in paras:
            if frag in para:
                j=re.sub(r'\s*\n\s*','',para)
                sents=re.findall(r'[^。！？!?]+[。！？!?」]*',j)
                for s in sents:
                    if frag[:8] in s: hit=s.strip(); break
                if not hit: hit=j
                break
        break
    r['full']=hit or frag
    out.append(r)
json.dump(out,open('corpus/full200.json','w',encoding='utf8'),ensure_ascii=False,indent=0)
for i,r in enumerate(out):
    print(i,r['label'][0],r['title'][:18],'|',r['full'][:160])
