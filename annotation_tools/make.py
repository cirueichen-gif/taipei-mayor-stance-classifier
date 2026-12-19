import json,random,re,html
D=r"C:/Users/cirue/Desktop/期中報告_台北市長輿情_20261025/ptt_crawl/"
bl=[json.loads(l) for l in open(D+"data/binary_labels.jsonl",encoding="utf8")]
posts=[json.loads(l) for l in open(D+"data/posts.jsonl",encoding="utf8")]
pf=json.load(open(D+"pilot/pilot_final.json",encoding="utf8"))
pf=pf if isinstance(pf,list) else pf.get("items",list(pf.values()))
gold={(p.get("title") or "").strip() for p in pf if isinstance(p,dict)}
byk={};byt={}
for p in posts:
    byk[(p.get("title"),p.get("author"))]=p.get("content","");byt.setdefault(p.get("title"),p.get("content",""))
c=[r for r in bl if r["title"].strip() not in gold]
random.Random(1219).shuffle(c)
out=[]
for r in c:
    t=byk.get((r["title"],r.get("author"))) or byt.get(r["title"]) or ""
    t=t.split("\n--\n")[0];t=re.sub(r"https?://\S+","",t).strip()
    if len(t)<30: continue
    out.append({"bid":r["bid"],"title":r["title"],"board":r.get("board",""),"date":r.get("date",""),"body":t[:2500]})
    if len(out)==200: break
tpl=open("label/tpl.html",encoding="utf8").read()
open("label/標註_200則.html","w",encoding="utf8").write(tpl.replace("__DATA__",json.dumps(out,ensure_ascii=False)))
print(len(out),len(gold))
