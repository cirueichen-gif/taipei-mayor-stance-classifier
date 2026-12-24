# Qwen3.5 9B 政黑立場 LoRA

以 4-bit QLoRA 微調 `Qwen/Qwen3.5-9B`，讓本地 9B 能判斷 2026 台北市長選舉 PTT 政黑發言的立場（綠／藍／中立），並輸出結構化短推理 JSON。外接知識庫 `../demo/entities.json` 只在推論端檢索注入，**不放入訓練資料**，也不必重訓即可更新詞條。

## 結果（2026-12-24 完成）

| 考卷 | 新版 `qwen35-9b-stance` | 舊版未微調 `qwen35-9b-local` |
|---|---|---|
| 反諷／反串 36 句 | **28/36 = 77.8%** | 21/36 = 58.3% |
| PTT 真人 150 句 | **98/150 = 65.3%** | 87/150 = 58.0% |
| 人工金標 69 篇 | 38/69 = 55.1% | 47/69 = 68.1% |
| 手冊十題 benchmark | **10/10 = 100%** | — |

- 反諷與 PTT 口語明顯進步，金標退步；金標仍低於小型 BERT 基準線（66%）。
- 四句驗收：罵沈句→藍 85%；沈伯洋記者會純行程句→中立 50/50；蔣萬安大巨蛋行程句→中立 50/50；大巨蛋漏水反諷句→綠 85%。
- 訓練：`train_loss` 0.0274，3 epochs、450 steps、1,200 訓練＋200 驗證；T4 約 5.7 小時。`metrics.json`、`epoch_benchmarks.jsonl`、`eval_results.json` 為原始紀錄。

## 資料（`data/`，共 1,400 筆）

- `train.jsonl` **1,200 筆**
  - 直白挺／罵 **30%**：挺沈／罵沈／挺蔣／罵蔣各 90 筆（1:1:1:1）
  - 反諷／反串 **30%**：360 筆，綠向 180／藍向 180
  - 中立／純新聞／無關句 **20%**：240 筆（純新聞行程 170＋無關日常 70）
  - 否定詞／雙實體比較 **20%**：240 筆（否定沈 60／否定蔣 60／比較綠 60／比較藍 60）
- `dev.jsonl` **200 筆**獨立驗證（直白 60／反諷 60／中立 40／否定比較 40），與訓練無重疊。
- 外部考卷：`eval_dlg.json` 36 句、`eval_gold.json` 69 篇、`eval_ptt.json` 150 句，全部未進訓練（`manifest.json` 的 `leak_overlap` 三項皆為空）。
- `benchmark_manual10.json`：手冊第 5 節 10 題五組 benchmark（實體偏差／否定反轉／雙實體比較／反諷反串／中立防腦補）。
- `system_prompt.txt`、`manifest.json`：系統提示詞、配比、筆數、seed 與防洩漏紀錄。

原始 25 篇人工標成中立的貼文有些其實帶明顯評論，為了不把「中立」教歪，沒有混進新版訓練；原始標註檔沒有改動。新版中立語料全部是人工撰寫的行程、公告與無關日常句。

## 輸出格式

每筆為 ChatML `messages`，user 只放原始句子，assistant 輸出 JSON：

```json
{"is_factual_only":false,"target":"蔣萬安","tone":"反諷批評","reason":"表面稱讚好棒棒，實際拿大巨蛋漏水酸蔣萬安，因此偏向綠方。","green_score":85,"blue_score":15}
```

- 非中立：85／15；中立：50／50，`is_factual_only:true` 用於純新聞／行程。
- `tone`：直白支持、直白批評、反諷批評、反串成支持者、客觀陳述、無關句、否定表態、雙實體比較。
- `reason` 最後明確收在「因此偏向綠方／藍方」或「因此中立」。

## 檔案

- `prepare_lora_data.py`：從 repo 的 `data/` 或評測語料產生平衡 SFT 資料（可用環境變數 `STANCE_REPO`、`LORA_DATA_OUT` 指定來源與輸出）
- `train_qwen35_9b_qlora.py`：4-bit NF4 QLoRA 訓練腳本（r=16、alpha=32、all-linear、lr 1e-4、Cosine Decay、3 epochs、max length 1536；T4 不把 embedding／lm_head 升 fp32；每 25 步存 checkpoint、可自動續訓）
- `train_qwen35_9b_lora.ipynb`：Colab 訓練→合併→GGUF 匯出筆記本
- `merge_lora_colab.py`：把 adapter 合併回 fp16 基底
- `LoRA_Qwen35_9B_colab_pack.zip`：上傳 Colab `/content` 的訓練包（含腳本、筆記本與資料）
- `Modelfile.stance`：Ollama 匯入設定（`FROM ./qwen35-9b-stance-q4_k_m.gguf`）
- `metrics.json`、`eval_results.json`、`epoch_benchmarks.jsonl`：訓練與完整評測結果

## Adapter 權重（Releases）

`adapter_model.safetensors` 為 165 MB，超過 GitHub 單檔 100 MB 限制，放在 [GitHub Releases v2.0](https://github.com/cirueichen-gif/taipei-mayor-stance-classifier/releases/tag/v2.0)：

- `lora_adapter.zip`（156.6 MB，內含 `lora_adapter/`：`adapter_model.safetensors`、`adapter_config.json`、`tokenizer.json` 等）
- SHA-256（zip）：`c226aa5ed112f6818826c086434dd716c056418ba7f4a1b417e9cdc048849beb`
- `LoRA_Qwen35_9B_colab_pack.zip`：repo 內另有同檔（SHA-256 `3a13b7e5e5c589174619d19146379f17cefaed2022cdc6a054e322203a76350a`）

下載解壓後的路徑會是 `lora_adapter/lora_adapter/...` 或 `lora_adapter/...`，依實際壓縮內容為準。

## 重現流程

1. 上傳 `LoRA_Qwen35_9B_colab_pack.zip` 到 Colab `/content` 並解壓到 `/content/stance_lora_pack`。
2. 選高記憶體 GPU（T4 16GB 可跑 QLoRA；合併與轉檔需要約 24GB 系統 RAM）。
3. 依序執行 `train_qwen35_9b_lora.ipynb`（訓練、合併、轉 f16、量化 Q4_K_M）。
4. 下載 `qwen35-9b-stance-q4_k_m.gguf`，放在 `Modelfile.stance` 旁或修改第一行路徑後匯入：

```bash
ollama create qwen35-9b-stance:latest -f Modelfile.stance
```

5. 啟動小站（見 `../demo/README.md`），預設就會用 `qwen35-9b-stance:latest`。舊版未微調的 `qwen35-9b-local:latest` 可保留回退。

本機（2026-12-24）已匯出的 GGUF 為 5.63 GB（SHA-256 `c389b1df…`），因超過 GitHub Release 單檔 2 GB 上限，未上傳；repo 提供可重現的訓練包與 adapter。
