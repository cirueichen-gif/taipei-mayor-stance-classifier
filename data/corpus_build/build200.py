import json,random,re,collections
L={'cand.json':open('corpus/lab1.txt').read().split(),
 'cand2.json':"8B 10B 11B 12B 17B 26B 28B 31B 55B 56B 58B 60B 66B 68B 70B 72B 81B 90B 96B 100B 110B 113B 115B 121B 126B 127B 135B 138B 142B 146B 152B 160B 185B 189B 191B 193B 194B 196B 99B 1B 38B 13G 14G 15G 18G 22G 24G 41G 49G 51G 54G 65G 82G 84G 86G 98G 102G 111G 122G 124G 134G 136G 145G 151G 155G 157G 159G 163G 168G 171G 180G 186G 195G 25G 78G".split(),
 'cand3.json':"8B 20B 27B 32B 48B 53B 104B".split()}
out=[]
for f,ls in L.items():
    d=json.load(open('corpus/'+f,encoding='utf8'))
    for t in ls:
        i,l=int(t[:-1]),t[-1]
        out.append(dict(id=f"{f[:-5]}-{i}",title=d[i]['title'],text=d[i]['text'],label={'G':'green','B':'blue'}[l]))
print(len(out),collections.Counter(o['label'] for o in out))
with open('corpus/ptt_200_ai.jsonl','w',encoding='utf8') as f:
    for o in out:f.write(json.dumps(o,ensure_ascii=False)+'\n')
rnd=random.Random(1219)
chk=rnd.sample([o for o in out if o['label']=='green'],20)+rnd.sample([o for o in out if o['label']=='blue'],20)
rnd.shuffle(chk)
json.dump(chk,open('corpus/check40_key.json','w',encoding='utf8'),ensure_ascii=False,indent=1)
pub=[dict(id=o['id'],title=o['title'],text=o['text']) for o in chk]
tpl=open("label/tpl.html",encoding="utf8").read()
tpl=tpl.replace("立場標註 200 則","抽查 40 句").replace('max="200"','max="40"').replace("lab200","check40").replace("human_200.json","human_check40.json")
tpl=tpl.replace("r.bid","r.id").replace("bid:r.id","id:r.id").replace("title:r.title","title:r.title,text:r.text")
tpl=tpl.replace("body.textContent=r.body","body.textContent=r.text").replace("t.textContent=r.title","t.textContent='（出自）'+r.title").replace("${r.board}　${r.date}","")
tpl=tpl.replace("max-height:55vh;overflow:auto;font:15px/1.6 inherit","font:24px/1.6 inherit")
open("corpus/抽查_40句.html","w",encoding="utf8").write(tpl.replace("__DATA__",json.dumps(pub,ensure_ascii=False)))
