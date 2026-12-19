# -*- coding: utf-8 -*-
"""驗證 notebook：語法、內嵌資料逐筆一致、可選的本機小規模 smoke test。"""
import ast
import base64
import json
import re
import sys
import zlib

NB = "stance_bert_colab.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
cells = nb["cells"]

# 1) 語法檢查（避開 ! 開頭的 shell 行）
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    src_chk = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
    if src_chk.strip():
        ast.parse(src_chk)
print("語法檢查：通過（%d 格程式碼）" % sum(1 for c in cells if c["cell_type"] == "code"))

# 2) 內嵌資料逐筆比對
src = "".join(cells[2]["source"])
m = re.search(r'DATA_B64 = """(.*?)"""', src, re.S)
obj = json.loads(zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8"))

real = [json.loads(l) for l in open(
    r"C:\Users\cirue\Desktop\期中報告_台北市長輿情_20261025\ptt_crawl\data\binary_labels.jsonl", encoding="utf-8")]
syn = [json.loads(l) for l in open("ds600/taipei_mayor_stance_synthetic_600.jsonl", encoding="utf-8")]
assert len(obj["real"]) == len(real) == 2013
for a, b in zip(obj["real"], real):
    assert (a["bid"], a["text"], a["label"]) == (b["bid"], b["title"], b["label"])
assert len(obj["syn"]) == len(syn) == 600
for a, b in zip(obj["syn"], syn):
    assert (a["id"], a["text"], a["label"], a["device"], a["surface_stance"]) == (
        b["id"], b["text"], b["label"], b["device"], b["surface_stance"])
print("內嵌資料：2013 筆真實與 600 筆合成，逐筆與來源一致")

if "--smoke" in sys.argv:
    # 3) 本機 CPU smoke test：直接執行 notebook 第 2～5 格（資料、設定、分詞、訓練函式），
    #    再拿 Hugging Face 的隨機小模型跑 40 筆，確認整條流程真的能跑
    import os
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

    g = {"__name__": "nb_smoke"}
    os.environ["STANCE_OUT_DIR"] = os.path.abspath("_smoke_out")
    os.makedirs(os.environ["STANCE_OUT_DIR"], exist_ok=True)
    for idx in (2, 3, 4, 5):  # 資料解碼、設定、分詞、訓練函式
        src = "".join(cells[idx]["source"])
        exec(compile(src, f"<cell {idx}>", "exec"), g)
    g["MAX_LEN"] = 64
    g["BATCH"] = 8
    g["EPOCHS"] = 1
    g["LR"] = 5e-5
    tok = g["AutoTokenizer"].from_pretrained("hf-internal-testing/tiny-random-bert")
    sub = g["real"].head(40)
    enc = g["tokenize"](sub["text"].tolist(), tok)
    enc = {k: list(v) for k, v in enc.items()}
    y = np.array([g["L2I"][x] for x in sub["label"]], dtype=int)
    pred, model = g["train_predict"](
        "hf-internal-testing/tiny-random-BertForSequenceClassification", enc, y, enc)
    print("smoke test：notebook 第 2～5 格實際執行成功，訓練 1 epoch 完成；acc %.2f" % (
        accuracy_score(y, pred)))
    print("smoke test：通過（CPU、隨機小模型、40 筆）")
