import json,sys,collections
d=json.load(open(sys.argv[1],encoding='utf8'))
M={'pro_blue_anti_green':'blue','pro_green_anti_blue':'green'}
out=[]
for s in d['samples']:
    if s['format']=='single_comment':
        out.append(dict(id=s['id'],text=s['utterance'],label=M.get(s['stance_label'],'neutral'),hard='反串' in ''.join(s['rhetorical_devices']),implied=s.get('implied_meaning',''),slang=s.get('slang_terms',[])))
    else:
        for i,t in enumerate(s['turns'],1):
            out.append(dict(id=f"{s['id']}-{i}",text=t['text'],label=M.get(t['speaker_stance'],'neutral'),hard='反串' in t['speaker'],implied='',slang=s.get('slang_terms',[])))
with open(sys.argv[2],'w',encoding='utf8') as f:
    for o in out: f.write(json.dumps(o,ensure_ascii=False)+'\n')
print(len(out),collections.Counter(o['label'] for o in out),'反串',sum(o['hard'] for o in out))
