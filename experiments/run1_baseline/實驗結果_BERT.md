# BERT 微調：實驗結果與執行說明（2026-12-19）

## 模型大小

- `ckiplab/bert-base-chinese`：BERT-base 架構，約 **1.1 億參數＝0.11B**（12 層、隱藏層 768、12 個注意力頭）。
- `hfl/chinese-macbert-base`：同樣 BERT-base 架構，約 **0.11B**。
- 兩者都是 Colab 免費 T4 幾分鐘就能微調完的大小。

## 檔案

| 檔案 | 說明 |
|---|---|
| `stance_bert_colab.ipynb` | 主交付：可在 Colab 直接跑的 BERT 微調 notebook，**資料已內嵌（base64+zlib）**，免上傳、免 Google Drive。含 E1–E6 與最終模型訓練、示範預測。 |
| `colab_run.py` | notebook 的等價 Python 腳本（拿掉 `!pip`，用 `colab-pro run --gpu T4` 可直接跑） |
| `colab_outputs/results.csv`、`results.json` | 六組實驗的 Accuracy、Macro-F1、Cohen's κ、混淆矩陣、每折標準差 |
| `colab_outputs/oof_predictions.csv` | E2–E6 每筆真實資料的 out-of-fold 預測，可拿去做混淆矩陣圖或錯誤分析 |
| `colab_outputs/tune_results.json` | 額外調參（5 epoch、lr 3e-5）的結果 |
| `build_notebook.py`、`verify_notebook.py` | 產生與驗證 notebook 的程式（可重現） |

## 實驗設計

- 真實資料：`binary_labels.jsonl` 2013 筆 PTT 非新聞貼文，只用 `title`（和 TF-IDF 基準相同的輸入）。綠 1277、藍 736；全猜綠的準確率 63.4%。
- 合成語料：600 筆（綠 300／藍 300，DeepSeek Flash 寫的）。
- 訓練：3 epochs、batch 32、lr 2e-5、max_len 128、linear warmup 10%、類別加權交叉熵、seed 1219。
- 切分：
  - 「同 TF-IDF 折」＝ `StratifiedKFold(5, shuffle=True, random_state=1219)`。
  - 「嚴格 5 折」＝ `StratifiedGroupKFold`，同標題（去空白、小寫）一定在同一折。真實資料有 362 筆同標題重複，所以嚴格版比較不會因重複字句而高估。

## 實際結果（2026-12-19 在 Colab T4 上跑完；本機沒有跑訓練）

| 代號 | 模型 | 訓練 → 測試 | Accuracy | Macro-F1 | κ |
|---|---|---|---|---|---|
| E1 | bert-base-chinese | 合成 600 → 真實 2013 | 0.599 | 0.480 | 0.017 |
| E2 | bert-base-chinese | 真實，同 TF-IDF 5 折 | 0.723 ± 0.018 | 0.704 | 0.408 |
| E3 | bert-base-chinese | 真實＋合成，同 TF-IDF 5 折 | 0.725 ± 0.019 | 0.702 | 0.404 |
| E4 | bert-base-chinese | 真實，嚴格 5 折（同標題同折） | 0.716 ± 0.015 | 0.700 | 0.401 |
| E5 | bert-base-chinese | 真實＋合成，嚴格 5 折 | 0.717 ± 0.022 | 0.699 | 0.399 |
| E6 | chinese-macbert-base | 真實＋合成，嚴格 5 折 | 0.724 ± 0.019 | 0.698 | 0.397 |
| 對照 A | TF-IDF + LR | 合成 600 → 真實 2013 | 0.553 | — | -0.088 |
| 對照 B | TF-IDF + LR | 真實，同 TF-IDF 5 折 | 0.732 | — | 0.422 |
| 對照 C | TF-IDF + LR | 真實＋合成，同 TF-IDF 5 折 | 0.742 | — | 0.433 |

混淆矩陣（列＝真實、欄＝預測，順序 藍、綠）：

- E2 `[[470, 266], [291, 986]]`（藍 470 對／266 錯、綠 291 錯／986 對）
- E3 `[[451, 285], [269, 1008]]`
- E4 `[[486, 250], [321, 956]]`
- E5 `[[475, 261], [308, 969]]`
- E6 `[[435, 301], [255, 1022]]`

額外調參（嚴格 5 折、bert-base-chinese）：5 epochs＋lr 3e-5 反而較差——只用真實 0.708（κ 0.387），真實＋合成 0.711（κ 0.383）。所以 notebook 維持 3 epochs、lr 2e-5。

## 怎麼解讀

- BERT 在這份「只有短標題」的 2013 筆資料上，和字元 n-gram TF-IDF 差不多（同折 72.3–72.5% vs 73.2–74.2%），甚至略低；沒有出現「語意模型大幅勝出」。
- 加 600 筆合成語料只變動 ±0.2 個百分點，在 5 折標準差（約 2 個百分點）內，等於沒差。合成語料單獨訓練（E1）也只比亂猜好一點（κ 0.017），再次證明它只能當補充、不能取代真實資料。
- MacBERT（E6）在嚴格 5 折、真實＋合成下 72.4%，比同條件的 BERT（E5）高 0.7 個百分點，差距仍在標準差內。
- 可能原因：輸入只有標題（平均 24 字），資訊量少；標註是弱標註（AI 標、confidence ≥ 0.7），天花板本來就有限；BERT-base 在 1600～2200 筆上微調資料量偏小。若想再拉開，可試：改用標題＋內文、或補更多真實人工標註。
- 誠實數字：真正該寫進報告的主結果是 **E4/E5（嚴格 5 折）71.6–71.7%**；E2/E3 的 72.3–72.5% 因為同標題重複跨折，稍微樂觀 0.6–0.8 個百分點。和 TF-IDF 比要拿同一組折（E2/E3 vs 對照 B/C）。

## notebook 怎麼跑

1. 在 Colab 選「檔案 → 上傳筆記本」選 `stance_bert_colab.ipynb`（或直接從雲端硬碟開），環境選 T4 GPU。
2. 執行全部格子。第一格 `pip install -U transformers scikit-learn pandas`；資料在第 2 格解開；第 6–8 格跑 E1–E6；第 9 格存表格與 oof；第 10 格用全部資料（真實＋合成）訓練最終模型並做 3 句示範預測。
3. 全部跑完約 20 分鐘（T4）。結果在 `/content/outputs/`：`results.csv`、`results.json`、`oof_predictions.csv`、`bert_base_chinese_stance/`（最終模型，HF `save_pretrained` 格式）與 `.zip`。
4. 同一份也可以在 Windows 用 `colab-pro run --gpu T4 --keep -s stance-bert colab_run.py` 跑（我就是這樣跑的，計算單位 131.60 → 131.18，用了 0.42）。

## 注意

- 這份 notebook 內嵌 **2013 筆真實 PTT 標題與弱標註、600 筆合成語料**，屬於私有資料，**不要公開分享、不要上傳公開 repo**。
- 合成語料 600 筆的格式與檢查：見先前的交付紀錄（綠藍各 300、非直白 396 筆、字面會猜錯或看不出 217 筆、重複 0）。
- 本機只做過語法檢查與第 2～5 格 CPU 小模型 smoke test（40 筆、1 epoch）；上面所有 Accuracy／κ 都是 Colab T4 實際跑出來的輸出，沒有整形。
