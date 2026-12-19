import json,sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score,cohen_kappa_score
mid=[json.loads(l) for l in open(sys.argv[1],encoding='utf-8')]
syn=[json.loads(l) for l in open(sys.argv[2],encoding='utf-8')]
mx=[d['title'] for d in mid]; my=[d['label'] for d in mid]
sx=[d['text'] for d in syn]; sy=[d['label'] for d in syn]
from collections import Counter; print('期中標籤',Counter(my))
def fit(X,y):
    v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True); m=LogisticRegression(max_iter=2000,class_weight='balanced'); m.fit(v.fit_transform(X),y); return v,m
v,m=fit(sx,sy); p=m.predict(v.transform(mx))
print('A 只用合成600訓練→測期中2013: acc %.3f kappa %.3f'%(accuracy_score(my,p),cohen_kappa_score(my,p)))
skf=StratifiedKFold(5,shuffle=True,random_state=1219)
for name,add in [('B 期中5折',False),('C 期中5折+合成600加進訓練',True)]:
    P=[None]*len(mx)
    for tr,te in skf.split(mx,my):
        X=[mx[i] for i in tr]; y=[my[i] for i in tr]
        if add: X+=sx; y+=sy
        v,m=fit(X,y); pp=m.predict(v.transform([mx[i] for i in te]))
        for i,q in zip(te,pp): P[i]=q
    print('%s: acc %.3f kappa %.3f'%(name,accuracy_score(my,P),cohen_kappa_score(my,P)))
