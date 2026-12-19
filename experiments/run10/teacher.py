import json,sys,os,re,urllib.request,concurrent.futures as cf
KEY=open(sys.argv[1]).read().strip();THINK=os.environ.get('THINK')=='1'
SYS=("你是熟悉台灣 PTT 政黑板（HatePolitics）文化的立場分析員。主題：2026 台北市長選舉。A＝綠方（沈伯洋／民進黨；其支持者常被稱青鳥、塔綠班、DPP）。B＝藍方（蔣萬安／國民黨；其支持者常被稱藍白、KMT、國民黨）。"
"請判斷發文者「真正」支持或偏向哪一方。鄉民常用反諷、反串、假裝稱讚、陰陽怪氣、引用對方說法再酸：字面誇某方，實際常是在酸他；罵某一方就是偏向另一方。"
"範例：「沈伯洋真的超強，空降台北沒幾個月就把市政名詞背起來了呢」→B（酸沈）。「蔣市長好棒棒，大巨蛋漏水都能說成特色」→A（酸蔣）。「笑死，老屋都更靠陪伴就會自己長大喔？文青治國先不要」→B。"
"只輸出 JSON：{\"ans\":\"A\"或\"B\",\"conf\":0到1的信心}")
def ask(t):
    body=json.dumps({"model":"deepseek-v4-flash",**({} if THINK else {"thinking":{"type":"disabled"}}),"messages":[{"role":"system","content":SYS},{"role":"user","content":"內容：\n"+t[:1500]}],"temperature":0,"max_tokens":(1500 if THINK else 40)}).encode()
    for _ in range(3):
        try:
            r=urllib.request.Request("https://api.deepseek.com/chat/completions",body,{"Authorization":"Bearer "+KEY,"Content-Type":"application/json"})
            j=json.load(urllib.request.urlopen(r,timeout=180));c=j['choices'][0]['message']['content']
            m=re.search(r'"ans"\s*:\s*"([AB])".*?"conf"\s*:\s*([\d.]+)',c,re.S)
            return (1 if m.group(1)=='A' else 0, float(m.group(2)), j.get('usage',{}))
        except Exception as e: err=e
    return (None,0,{})
def run(texts):
    with cf.ThreadPoolExecutor(16) as ex: return list(ex.map(ask,texts))
if __name__=='__main__':
    mode=sys.argv[2]
    if mode=='eval':
        out={}
        for k in ['dlg','gold','ptt']:
            d=json.load(open(f'交付/{k}.json',encoding='utf8'))
            r=run([x['t'] for x in d]);ok=[a==x['y'] for (a,_,_),x in zip(r,d)]
            out[k+'_fail']=sum(a is None for a,_,_ in r);out[k]=f"{sum(ok)}/{len(d)}={sum(ok)/len(d):.3f}"
            tok=sum(u.get('prompt_tokens',0)+u.get('completion_tokens',0) for _,_,u in r);out[k+'_tok']=tok
        print(json.dumps(out,ensure_ascii=False))
