import json,sys,os
os.environ['THINK']='1'
sys.argv=[sys.argv[0],sys.argv[1],'x']
import importlib.util
spec=importlib.util.spec_from_file_location('t','run10/teacher.py');t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
rows=json.load(open('run10/posts2013.json',encoding='utf8'))
r=t.run([x['title']+'\n'+x['body'] for x in rows])
tok=0
for x,(a,c,u) in zip(rows,r): x['teacher']=a;x['conf']=c;tok+=u.get('prompt_tokens',0)+u.get('completion_tokens',0)
json.dump(rows,open('run10/teacher_labels.json','w',encoding='utf8'),ensure_ascii=False)
ok=[x for x in rows if x['teacher'] is not None]
print('labeled',len(ok),'fail',len(rows)-len(ok),'green',sum(x['teacher'] for x in ok),'tokens',tok)
print('agree_with_midterm',round(sum((x['old']=='綠')==(x['teacher']==1) for x in ok)/len(ok),3))
import collections;print(collections.Counter(round(x['conf'],1) for x in ok))
