import json,re,random
P='C:/Users/cirue/Desktop/期中報告_台北市長輿情_20261025/ptt_crawl/data/posts.jsonl'
kw='蔣寶|寶立|蔣稿|安空|晚安|萬安三寶|甘蔗|小卷|危機分|5告讚|5能為力|撲馬|Puma|洋流|小水滴|小螺絲|黑熊|三規一章|陪伴|已讀亂回|順起來|靠3|青鳥|塔綠班|綠共|藍白|小草|台北安可|大巨蛋|輝達|鮮奶|萬安警報|順報|問A答B|文青'
r=re.compile(kw,re.I); seen=set(); out=[]
for l in open(P,encoding='utf8'):
    p=json.loads(l); t=(p.get('content') or '')
    n=0
    for s in re.split(r"[。！？!?\n]+",t):
        s=re.sub(r'^[:：※> ]+','',s.strip()).strip(" 　\t")
        if 10<=len(s)<=80 and r.search(s) and s not in seen and n<2:
            seen.add(s); n+=1; out.append(dict(title=p.get('title',''),text=s))
print(len(out)); random.seed(1219); random.shuffle(out)
json.dump(out[460:],open('corpus/cand3.json','w',encoding='utf8'),ensure_ascii=False,indent=0)
