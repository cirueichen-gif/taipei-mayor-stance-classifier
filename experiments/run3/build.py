import json,base64,zlib,re
L={'綠':1,'green':1,'藍':0,'blue':0}
ptt=[{'t':x['text'],'y':L[x['label']]} for x in map(json.loads,open('corpus/ptt_clean_v2.jsonl',encoding='utf-8'))]
syn=[{'t':x['text'],'y':L[x['label']]} for x in map(json.loads,open('ds600/taipei_mayor_stance_synthetic_600.jsonl',encoding='utf-8'))]
dlg=[{'t':x['text'],'y':L[x['label']],'id':x['id']} for x in map(json.loads,open('corpus/dialogues_sentences.jsonl',encoding='utf-8')) if x['label'] in L]
old=json.loads(zlib.decompress(base64.b64decode(re.search(r'b64decode\("([^"]+)"',open('run2/colab_gold.py',encoding='utf-8').read()).group(1))))
gold=[{'t':g['title']+'。'+g['body'],'y':L[g['label']]} for g in old['gold']]
print(len(ptt),len(syn),len(dlg),len(gold),sum(x['y'] for x in gold))
blob=base64.b64encode(zlib.compress(json.dumps({'ptt':ptt,'syn':syn,'dlg':dlg,'gold':gold},ensure_ascii=False).encode())).decode()
open('run3/colab_run3.py','w',encoding='utf-8').write(open('run3/tpl.py',encoding='utf-8').read().replace('@@DATA@@',blob))
