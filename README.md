# 台北市長選舉 PTT 立場分類（綠／藍，含反諷與反串）

物聯網與大數據概論 期末專題。輸入一句 PTT 政黑板的發言，判斷發文者實際偏向哪一方：

- **綠**：沈伯洋／民進黨（y=1）
- **藍**：蔣萬安／國民黨（y=0）

難點在於反諷和反串。例如字面上在誇某一方，實際上是在酸他。

## 2026-12-24 更新：本地 9B LoRA 與小站

新增兩個資料夾：

- `demo/`：本機「政黑立場小站」。預設用自己的本地 9B（Qwen3.5 9B + 政黑立場 LoRA），一鍵啟動並預載模型；推理前先從外接知識庫 `demo/entities.json`（19 筆人物、政黨、事件與別名）檢索命中詞條注入提示詞；保留「接 API」與小型 BERT 基準線模式。頁面可打開知識庫檢視、搜尋詞條，並列出每次命中的詞條。
- `lora/`：Qwen3.5 9B 的 4-bit QLoRA 訓練包、1,200 筆訓練＋200 筆驗證資料、Colab 筆記本、合併與 GGUF 匯出腳本、完整評測結果。adapter 權重（165 MB）放在 [Releases v2.0](https://github.com/cirueichen-gif/taipei-mayor-stance-classifier/releases/tag/v2.0)。

| 版本 | 做法 | 反諷考卷 36 句 | 金標 69 篇 | PTT 真人 150 句 |
|---|---|---|---|---|
| 本地 9B LoRA `lora/` | Qwen3.5 9B QLoRA（r=16, alpha=32, all-linear）＋外接知識庫檢索 | 0.778（28/36） | 0.551（38/69） | 0.653（98/150） |

手冊十題 benchmark 10/10。相較舊版未微調的本地 9B（0.583／0.681／0.580），反諷與 PTT 口語有進步，但金標退步，仍低於 BERT 基準線的 0.66。外部知識庫只在推論端檢索，不放進訓練資料。詳細說明見 `demo/README.md`、`lora/README.md`。

## 兩個版本

| 版本 | 做法 | 考卷 36 句 | 金標 69 篇 | PTT 真人 150 句 |
|---|---|---|---|---|
| 雲端版 `cloud/` | DeepSeek v4-flash 思考模式，靠提示詞判斷，不訓練 | **0.972** | **0.696** | **0.920** |
| 本地版 `local/` | 微調 ckiplab/bert-base-chinese（0.1B），可離線執行 | 0.80 | 0.66 | 5 折交叉驗證約 0.71 |
| 本地 9B LoRA `lora/` | 微調 Qwen3.5 9B（Qwen3.5 9B QLoRA）＋外接知識庫檢索 | 0.778 | 0.551 | 0.653 |

本地版的分數是 3 個 seed 的平均。雲端版是單次結果，金標有 1 篇因為 API 呼叫失敗，直接算錯。

### 雲端版
提示詞已經內建在 `cloud/predict_cloud.py`，包含規則和 3 個範例；範例已確認不跟考卷撞題。程式只用 Python 標準函式庫，金鑰要自己準備。

```bash
export DEEPSEEK_API_KEY=你的金鑰       # Windows: set DEEPSEEK_API_KEY=...
python cloud/predict_cloud.py - one "蔣市長好棒棒，大巨蛋漏水都能說成特色"
# → {"label": "綠", "conf": 0.9}
python cloud/predict_cloud.py - eval     # 重跑三份測試集（約 17 萬 token）
```
`THINK=0` 會關閉思考模式，比較便宜，但準確率會降到大約 0.83／0.68／0.91。

### 本地版
```bash
pip install torch transformers
# 從 Releases 下載 final_model.zip，解壓到 local/final_model/
python local/predict.py "沈伯洋真的超強，空降台北沒幾個月就把市政名詞背起來了呢"
```
訓練設定：lr 2e-5、batch 16、4 epochs、fp16，在 Colab T4 上訓練。訓練資料是 PTT 真人 150 句，加上生成句 600 句。

## 資料 `data/`

| 路徑 | 內容 |
|---|---|
| `eval/dlg.json` | 考卷：36 句反諷／反串對話句 |
| `eval/gold.json` | 金標：69 篇人工標註的 PTT 文章 |
| `eval/ptt.json` | PTT 真人句 150 句，人工標註（綠 82／藍 68） |
| `train/syn.json` | 訓練用生成句 600 句 |
| `train/sarc600.json`、`train/taipei_mayor_stance_synthetic_600.jsonl` | 含修辭手法標記（直白、反諷、反串…）的生成語料 600 句 |
| `train/ptt_clean_v3.jsonl` | 清理後的 PTT 句子 |
| `teacher/posts2013.json` | 期中爬取的 PTT 非新聞文章 1943 篇，已排除金標用到的文章 |
| `teacher/teacher_labels.json` | DeepSeek 老師標註的 1933 篇，跟期中標註的一致率 83% |
| `human_annotations/` | 整學期人工標註原始紀錄：共 492 篇／句（去重後，不含 RQ2 55 篇判讀），細項見 `data/human_annotations/README.md` |
| `corpus_build/` | 挑句、清理、標註過程的中間檔和腳本 |

`annotation_tools/` 是人工標註和抽查用的網頁。

### 人工標註量

README 其他地方的「真人 150 句」是最後保留進訓練與評測的句子數，不是總標註量。整學期親手標註**近 500 篇／句**（去重後 492 篇／句）：

- 期中 PTT 黃金標準 100 篇（綠 47／藍 22／中立 23／無法判定 8；其中二元可用的 69 篇成為 `eval/gold.json`）
- 期中新聞 100 篇（綠 60／藍 26／無法判定 14）
- 期末句子 227 句（第一批 103、抽查 40、第二批 100，去重 16；保留 150 句、剔除 77 句）
- 期末貼文抽查 65 篇（綠 25／藍 13／中立 25／無法判定 2）

## 試過的方法 `experiments/`
格式是考卷／金標／生成句測試，都取 3 個 seed 的平均。

| 方法 | 結果 | 結論 |
|---|---|---|
| bert-base（現行） | 0.80／0.66／0.56 | 採用 |
| 再加 600 句生成句 | 0.77／0.61／0.79 | 生成句分數變高，但真實句子變差 |
| 雙模型（分開判斷字面和反諷） | 0.64／0.46／0.89 | 遇到真實句子就失準 |
| Qwen2.5-3B 加 LoRA | 0.66／0.60／0.52 | 資料太少，大模型反而背題 |
| 1.5B／3B 不訓練直接考 | 0.42／0.67、0.33／0.48 | 看不懂反諷 |
| 加文章標題當上下文 | 交叉驗證從 0.71 降到 0.65 | 沒幫助 |
| 蒸餾：DeepSeek 標 1933 篇，再拿來訓練 bert | 0.80／0.63 | 學生沒學到老師的能力 |
| DeepSeek 思考模式，用提示詞判斷 | 0.97／0.70 | 採用為雲端版 |

`run1_baseline` 到 `run10` 是各次在 Colab 上跑的腳本，包括嵌入的資料和完整輸出 log。

## 使用的 AI 模型與資料處理

| 用途 | 使用模型 | 紀錄位置 |
|---|---|---|
| 雲端分類器（`cloud/`） | DeepSeek v4-flash 思考模式，只靠提示詞 | `cloud/predict_cloud.py` |
| 老師標註（`teacher_labels.json`） | DeepSeek v4-flash 思考模式 | 每筆有 `teacher`（1／0）與 `conf` |
| 生成語料 600 句（`train/`） | DeepSeek Flash（`generator: deepseek-flash`） | `taipei_mayor_stance_synthetic_600.jsonl` 每筆都有標；`syn.json`、`sarc600.json` 是同一批文本的精簡版，沒有 `generator` 欄位 |
| 本地分類器（`local/`） | 微調 `ckiplab/bert-base-chinese`（非生成式） | `local/final_model/` |
| 對照實驗 | Qwen2.5-1.5B／3B（裸考）、Qwen2.5-3B + LoRA | `experiments/run7` |
| 期中 2,013 篇弱標籤（`old` 欄位） | DeepSeek 自動標註 | 期中報告流程 |

去識別化：`data/teacher/posts2013.json` 與 `teacher_labels.json` 已移除 PTT 的作者、看板、日期等結構化欄位，保留 `bid`、標題、內文與 `old` 弱標籤；但內文仍保留公開 PTT 的引述帳號（561/1943 篇有「引述《帳號》」）、連結（703/1943 篇）等，`eval/gold.json` 也有 10/69 篇含引述帳號，因此屬於**部分去識別化**，尚未做全文匿名化。

## 限制
- 最後保留進訓練與評測的真人標註是 150 句（整學期人工標註共 492 篇／句，見 `data/human_annotations/`），分數會有幾個百分點的誤差。
- 雲端版每次判斷都要呼叫付費 API，也要連網。
- 生成語料是 LLM 產生的，句型比真實留言整齊。

## 授權
- 程式碼（`cloud/`、`local/`、`annotation_tools/`、`experiments/` 內的腳本）採 MIT License，見 `LICENSE`。
- `data/` 的語料整理自公開的 PTT 政黑板文章與留言，僅供學術研究與課堂作業使用；原文著作權屬原作者。
- 金鑰不會放在 repo；雲端版請自行設定 `DEEPSEEK_API_KEY`。
