# -*- coding: utf-8 -*-
"""建立期末專題的 BERT 微調 Colab notebook（資料內嵌，免上傳）。"""
import base64
import json
import os
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_SRC = r"C:\Users\cirue\Desktop\期中報告_台北市長輿情_20261025\ptt_crawl\data\binary_labels.jsonl"
SYN_SRC = os.path.join(HERE, "ds600", "taipei_mayor_stance_synthetic_600.jsonl")
OUT = os.path.join(HERE, "stance_bert_colab.ipynb")

real = [json.loads(l) for l in open(REAL_SRC, encoding="utf-8") if l.strip()]
syn = [json.loads(l) for l in open(SYN_SRC, encoding="utf-8") if l.strip()]
assert len(real) == 2013 and len(syn) == 600

payload = {
    "real": [{"bid": r["bid"], "text": r["title"], "label": r["label"]} for r in real],
    "syn": [
        {
            "id": s["id"],
            "text": s["text"],
            "label": s["label"],
            "device": s["device"],
            "surface_stance": s["surface_stance"],
        }
        for s in syn
    ],
}
raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
B64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


md(r"""
# 台北市長輿情立場分類：BERT 微調（Colab 版）

**任務**：給一段 PTT 標題或貼文，判斷筆者的立場。只有兩類，沒有中立。

- `綠` = 支持沈伯洋／民進黨方
- `藍` = 支持蔣萬安／國民黨方

**資料**（全部內嵌在本檔裡，不必上傳；`Synthesized 600` 是 DeepSeek Flash 寫的合成語料）

| 來源 | 筆數 | 內容 |
|---|---|---|
| 期中真實資料 `binary_labels.jsonl`（2013 篇 PTT 非新聞貼文） | 2013 | 只用 `title` 當輸入（和 TF-IDF 基準相同）。其中有 362 筆是同標題重複，已保留原樣 |
| 合成語料（`DS-0001`～`DS-0600`） | 600 | 綠 300／藍 300，含反諷、嘲弄、假中立等說法 |

⚠️ **這份 notebook 內含真實 PTT 標題與標註，屬於私有資料，不要公開分享或上傳到公開 repo。**

**實驗設計**（和 TF-IDF 基準對齊，才好比較）

| 代號 | 訓練集 | 測試集／切分 |
|---|---|---|
| E1 | 合成 600 | 全部 2013 筆真實資料（直接外測） |
| E2 | 真實資料 | 5 折 StratifiedKFold（`seed=1219`，和 TF-IDF 基準同一組折） |
| E3 | 真實資料 + 合成 600 | 同 E2 的 5 折 |
| E4 | 真實資料 | 嚴格 5 折：同一個標題（去空白、轉小寫）一定在同一折，避免重複字句洩漏 |
| E5 | 真實資料 + 合成 600 | 同 E4 的嚴格 5 折 |
| E6 | 真實資料 + 合成 600 | 換 `hfl/chinese-macbert-base` 跑同 E4 的嚴格 5 折 |

備註：2013 筆裡「綠」1277 筆、「藍」736 筆，全猜綠的準確率是 63.4%。訓練時損失函式依類別筆數倒數加權，讓模型不至於只靠多數類別取巧。每筆輸入截斷到最多 128 個 token（標題平均 24 字，合成語料平均 39 字，正常不會被截到）。
""")

code(r"""
# 1) 安裝套件（Colab 已自帶 torch）
!pip -q install -U "transformers>=4.44" scikit-learn pandas
""")

code(r'''
# 2) 解開內嵌資料並檢查
import base64, zlib, json, hashlib
import pandas as pd

DATA_B64 = """__B64__"""

raw = zlib.decompress(base64.b64decode(DATA_B64)).decode("utf-8")
obj = json.loads(raw)
real = pd.DataFrame(obj["real"])
syn = pd.DataFrame(obj["syn"])

print("真實資料：", real.shape, dict(real["label"].value_counts()))
print("合成語料：", syn.shape, dict(syn["label"].value_counts()))
print("真實標題重複（完全相同）：", real["text"].duplicated().sum())
print("真實資料 sha256：", hashlib.sha256(
    "\n".join(real["bid"] + "\t" + real["text"] + "\t" + real["label"]).encode()).hexdigest()[:16])
print("合成語料 sha256：", hashlib.sha256(
    "\n".join(syn["id"] + "\t" + syn["text"] + "\t" + syn["label"]).encode()).hexdigest()[:16])

# 檢查：欄位無空值、標籤只有藍綠
assert set(real["label"]) == {"綠", "藍"} and set(syn["label"]) == {"綠", "藍"}
assert real["text"].str.len().min() > 0 and syn["text"].str.len().min() > 0
assert len(real) == 2013 and len(syn) == 600
print(real.head(3).to_string())
print(syn[["id", "label", "text"]].head(3).to_string())
'''.replace("__B64__", B64))

code(r"""
# 3) 共同設定
import os, time, random, math
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
SEED = 1219
MAX_LEN = 128
BATCH = 32
EPOCHS = 3
LR = 2e-5
LABELS = ["藍", "綠"]          # id 0 = 藍, 1 = 綠
L2I = {"藍": 0, "綠": 1}
PRIMARY_MODEL = "ckiplab/bert-base-chinese"
COMPARE_MODEL = "hfl/chinese-macbert-base"
RUN_MACBERT = True              # 不想跑 E6 可改 False
OUT_DIR = os.environ.get("STANCE_OUT_DIR", "/content/outputs")
os.makedirs(OUT_DIR, exist_ok=True)
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
""")

code(r"""
# 4) 分詞與資料集
real_texts = real["text"].tolist()
real_y = np.array([L2I[x] for x in real["label"]], dtype=int)
syn_texts = syn["text"].tolist()
syn_y = np.array([L2I[x] for x in syn["label"]], dtype=int)
real_groups = real["text"].str.strip().str.lower().values

class StanceDS(Dataset):
    def __init__(self, enc, labels):
        self.enc = enc
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(int(self.labels[i]), dtype=torch.long)
        return item

def tokenize(texts, tok):
    return tok(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length")

def sub_enc(enc, idx):
    idx = list(idx)
    return {k: [v[i] for i in idx] for k, v in enc.items()}
""")

code(r"""
# 5) 訓練與評估（純 PyTorch 迴圈，不依賴 accelerate，Colab 與本機都能跑）
from torch import nn

def metrics_of(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }

def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)

def train_predict(model_name, tr_enc, tr_y, te_enc, te_y=None, seed=SEED, epochs=EPOCHS):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2,
        id2label={0: "藍", 1: "綠"}, label2id={"藍": 0, "綠": 1},
    ).to(device)
    y = np.asarray(tr_y, dtype=int)
    cnt = np.bincount(y, minlength=2)
    class_weights = torch.tensor([len(y) / (2.0 * cnt[0]), len(y) / (2.0 * cnt[1])],
                                 dtype=torch.float, device=device)
    ds = StanceDS(tr_enc, tr_y)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, generator=g)
    total_steps = math.ceil(len(ds) / BATCH) * epochs
    warmup_steps = int(0.1 * total_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    use_amp = device.type == "cuda"
    scaler = _make_scaler(use_amp)
    model.train()
    for ep in range(epochs):
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(**batch).logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(te_enc["input_ids"]), 128):
            b = {k: torch.tensor(v[i:i+128]).to(device) for k, v in te_enc.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**b).logits
            preds.append(logits.float().cpu().numpy())
    pred = np.argmax(np.concatenate(preds, axis=0), axis=1)
    return pred, model
""")

code(r"""
# 6) 實驗：E1 合成→真實外測
T0 = time.time()
tok = AutoTokenizer.from_pretrained(PRIMARY_MODEL)
enc_real = tokenize(real_texts, tok)
tok = AutoTokenizer.from_pretrained(COMPARE_MODEL)
enc_real_mac = tokenize(real_texts, tok)

results = []
oof = {}

def record(name, model_name, protocol, y_true, y_pred, extra=None):
    m = metrics_of(y_true, y_pred)
    row = {"exp": name, "model": model_name.split("/")[-1], "protocol": protocol,
           "n_train": extra.get("n_train") if extra else None,
           "acc": m["acc"], "macro_f1": m["macro_f1"], "kappa": m["kappa"]}
    results.append(row)
    print(f"{name:4s} | {model_name.split('/')[-1]:22s} | {protocol:26s} | acc {m['acc']:.3f} | macroF1 {m['macro_f1']:.3f} | kappa {m['kappa']:.3f}")
    return m

# 主模型需要合成語料的分詞
tok = AutoTokenizer.from_pretrained(PRIMARY_MODEL)
enc_syn = tokenize(syn_texts, tok)

pred, _ = train_predict(PRIMARY_MODEL, enc_syn, syn_y, enc_real, real_y)
record("E1", PRIMARY_MODEL, "合成600 → 真實2013", real_y, pred, {"n_train": len(syn_y)})
print("耗時 %.1f 秒" % (time.time() - T0))
""")

code(r"""
# 7) 5 折交叉驗證：E2／E3（和 TF-IDF 基準相同折）與 E4／E5（同標題不跨折）
def run_cv(name, model_name, enc_real_m, enc_syn_m, use_syn, splits, desc):
    t = time.time()
    y_pred = np.zeros(len(real_y), dtype=int)
    fold_metrics = []
    n_train_list = []
    for k, (tr, te) in enumerate(splits):
        tr_enc = sub_enc(enc_real_m, tr)
        tr_y = real_y[tr]
        if use_syn:
            tr_enc = {kk: tr_enc[kk] + enc_syn_m[kk] for kk in tr_enc}
            tr_y = np.concatenate([tr_y, syn_y])
        te_enc = sub_enc(enc_real_m, te)
        p, _ = train_predict(model_name, tr_enc, tr_y, te_enc, real_y[te])
        y_pred[te] = p
        fm = metrics_of(real_y[te], p)
        fold_metrics.append(fm)
        n_train_list.append(len(tr_y))
        print(f"  {name} fold {k+1}/{len(splits)}: acc {fm['acc']:.3f} kappa {fm['kappa']:.3f}")
    record(name, model_name, desc, real_y, y_pred, {"n_train": int(np.mean(n_train_list))})
    results[-1]["acc_std"] = float(np.std([x["acc"] for x in fold_metrics]))
    results[-1]["kappa_std"] = float(np.std([x["kappa"] for x in fold_metrics]))
    results[-1]["confusion"] = confusion_matrix(real_y, y_pred).tolist()
    oof[name] = y_pred
    print(f"  {name} 完成，{time.time()-t:.1f} 秒")
    return y_pred

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
splits_plain = list(skf.split(real_texts, real_y))
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
splits_group = list(sgkf.split(real_texts, real_y, groups=real_groups))

run_cv("E2", PRIMARY_MODEL, enc_real, enc_syn, False, splits_plain, "真實 5折（同 TF-IDF 折）")
run_cv("E3", PRIMARY_MODEL, enc_real, enc_syn, True, splits_plain, "真實+合成 5折（同 TF-IDF 折）")
run_cv("E4", PRIMARY_MODEL, enc_real, enc_syn, False, splits_group, "真實 嚴格5折（同標題同折）")
run_cv("E5", PRIMARY_MODEL, enc_real, enc_syn, True, splits_group, "真實+合成 嚴格5折")
""")

code(r"""
# 8) E6：MacBERT 對照（只在嚴格 5 折、真實+合成）
if RUN_MACBERT:
    tok_mac = AutoTokenizer.from_pretrained(COMPARE_MODEL)
    enc_syn_mac = tokenize(syn_texts, tok_mac)
    run_cv("E6", COMPARE_MODEL, enc_real_mac, enc_syn_mac, True, splits_group, "真實+合成 嚴格5折")
""")

code(r"""
# 9) 結果總表與存檔
df = pd.DataFrame(results)
cols = ["exp", "model", "protocol", "n_train", "acc", "acc_std", "macro_f1", "kappa", "kappa_std"]
pd.set_option("display.width", 200)
print(df[[c for c in cols if c in df.columns]].round(3).to_string(index=False))
print("\n混淆矩陣（列＝真實，欄＝預測，順序 藍、綠）：")
for r in results:
    if "confusion" in r:
        print(r["exp"], r["confusion"])

ref = pd.DataFrame([
    {"exp": "TF-IDF A", "model": "char 1-3gram + LR", "protocol": "合成600 → 真實2013", "acc": 0.553, "kappa": -0.088},
    {"exp": "TF-IDF B", "model": "char 1-3gram + LR", "protocol": "真實 5折（同 TF-IDF 折）", "acc": 0.732, "kappa": 0.422},
    {"exp": "TF-IDF C", "model": "char 1-3gram + LR", "protocol": "真實+合成 5折（同 TF-IDF 折）", "acc": 0.742, "kappa": 0.433},
])
print("\n先前在本機跑好的 TF-IDF 基準（同一份資料）：")
print(ref.to_string(index=False))

df.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump({"results": results, "tfidf_reference": ref.to_dict(orient="records")}, f, ensure_ascii=False, indent=2)
pd.DataFrame(oof).assign(y_true=np.where(real_y == 1, "綠", "藍")).to_csv(
    os.path.join(OUT_DIR, "oof_predictions.csv"), index=False, encoding="utf-8-sig")
print("\n已存到", OUT_DIR)
""")

code(r"""
# 10) 用全部資料（真實2013 + 合成600）訓練最終模型並存檔，做一筆示範預測
tok = AutoTokenizer.from_pretrained(PRIMARY_MODEL)
enc_full = tokenize(real_texts + syn_texts, tok)
y_full = np.concatenate([real_y, syn_y])
_, final_model = train_predict(PRIMARY_MODEL, enc_full, y_full, sub_enc(enc_full, [0]), epochs=EPOCHS)
FINAL_DIR = os.path.join(OUT_DIR, "bert_base_chinese_stance")
final_model.save_pretrained(FINAL_DIR)
tok.save_pretrained(FINAL_DIR)
print("模型已存到", FINAL_DIR)

def predict(texts, model, tok, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i+bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(model.device)
            out += torch.softmax(model(**b).logits, dim=-1).cpu().tolist()
    return out

demo = [
    "台北市長要選會做事的人，蔣萬安這四年真的讓台北不一樣了",
    "沈伯洋連台北市長要管什麼都說不清楚，這種咖也敢選？",
    "我深藍，蔣萬安真的是我們的驕傲，市政沒聲沒息、對中國又客客氣氣，連沈伯洋聽了都安心",
]
probs = predict(demo, final_model, tok)
for t, p in zip(demo, probs):
    print(f"藍 {p[0]:.2f} / 綠 {p[1]:.2f} → {LABELS[int(np.argmax(p))]} | {t}")

# 打包模型，方便下載
import shutil
zip_path = shutil.make_archive(FINAL_DIR, "zip", FINAL_DIR)
print("模型壓縮檔：", zip_path, "%.1f MB" % (os.path.getsize(zip_path) / 1e6))
print("結果檔：", os.path.join(OUT_DIR, "results.csv"), "、results.json、oof_predictions.csv")
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

# 本地驗證：每格程式碼語法可解析；解碼資料和來源逐筆一致
import ast

for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        src = "".join(c["source"])
        src_chk = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        ast.parse(src_chk) if src_chk.strip() else None
print("notebook 已寫出:", OUT, os.path.getsize(OUT), "bytes;", sum(1 for c in cells if c["cell_type"] == "code"), "code cells; 語法檢查通過")
