# 用法：先把 final_model.zip 解壓到 final_model\，再執行 python predict.py "句子"
import sys,os,torch
M=os.path.join(os.path.dirname(os.path.abspath(__file__)),'final_model')
from transformers import AutoTokenizer,AutoModelForSequenceClassification
tok=AutoTokenizer.from_pretrained(M);m=AutoModelForSequenceClassification.from_pretrained(M).eval()
for s in sys.argv[1:]:
    p=torch.softmax(m(**tok(s,return_tensors='pt',truncation=True,max_length=128)).logits,-1)[0]
    print(('綠' if p[1]>p[0] else '藍'),f'綠{p[1]:.2f} 藍{p[0]:.2f}',s)
