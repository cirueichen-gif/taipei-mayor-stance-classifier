# 政黑立場小站

把期末專題的立場分類做成一個本機網頁：貼上一句發言，讓模型給出綠／藍／中立、兩邊機率與理由。預設用自己訓練的本地 9B（政黑立場 LoRA），另外保留「接 API」與小型 BERT 基準線兩種模式。

- 小站位置：本資料夾 `demo/`
- 網址：`http://127.0.0.1:8765`（若 8765 被佔用，Windows 啟動器會自動往後找）
- 預設模式：我的 9B — Ollama 的 `qwen35-9b-stance:latest`（Qwen3.5 9B + 政黑立場 LoRA，Q4_K_M；舊版 `qwen35-9b-local:latest` 保留可回退）
- 外接知識庫：`entities.json`（19 筆詞條），推理前即時檢索注入；頁面上方「打開知識庫」可檢視全部詞條，判斷結果下方會列出這次命中的詞條。API 與本地 9B 兩種模式都會用
- 接 API：OpenAI 相容的 `/chat/completions`，用自己的金鑰呼叫外部模型
- 小型 BERT 基準線：`model/final_model`（`ckiplab/bert-base-chinese` 微調，0.1B，約 391 MB；從 Releases v1.0 下載 `final_model.zip` 解壓到此）

## 啟動方式

### Windows 一鍵啟動

雙擊小站捷徑（指向 `pythonw launcher.pyw`）會依序：

1. 確認 Ollama 服務（沒開就背景啟動）
2. 預載 `qwen35-9b-stance:latest` 進顯存（約 10 秒）
3. 啟動小站伺服器，開好瀏覽器並停在「我的 9B」分頁

若捷徑不見了，在本資料夾執行：

```powershell
pythonw .\launcher.pyw
```

`launcher.pyw` 內的 `OLLAMA_MODELS` 預設指向 `K:\FishHome-Models\ollama`，可依你的模型存放位置修改；`OLLAMA_MODEL` 可用環境變數 `STANCE_OLLAMA_MODEL` 覆蓋。

### 直接開伺服器（前景、可看 Console）

```powershell
pip install torch transformers
python .\app.py --port 8765
```

需要 Ollama 已在執行且 `qwen35-9b-stance:latest` 已匯入（訓練與匯入方式見 `../lora/README.md`）。BERT 模式需要 `model/` 下的權重；沒有權重時 BERT 模式不可用。

## 三種模式

### 我的 9B（預設）

Qwen3.5 9B + 2026-12-24 訓練的政黑立場 LoRA（`qwen35-9b-stance:latest`，Q4_K_M，約 5.6 GB 顯存）。關掉思考、要求只回 JSON；推理前會先從外接知識庫 `entities.json` 檢索命中詞條並注入提示詞，回覆再經答案／理由一致性檢查，對不上就丟棄。系統提示詞第 6 條：若句子僅稱讚或討論第三勢力（如柯文哲／民眾黨），或明確表示對藍綠兩方都失望、都不投，一律視為中立（50／50），不可強行歸類為藍方或綠方。

評測（2026-12-24）：反諷考卷 28/36＝77.8%、PTT 150 句 98/150＝65.3%、金標 38/69＝55.1%、手冊十題 10/10。金標比舊版 68.1% 低，但反諷與 PTT 有進步；舊 `qwen35-9b-local:latest` 保留可回退。原始結果見 `../lora/eval_results.json` 與 `eval/qwen35_9b_results.json`。

### 接 API（選用）

填供應商、API Base URL、模型名稱與 API Key。預設 DeepSeek：`https://api.deepseek.com`、`deepseek-v4-flash`、思考模式開；頁面使用的系統提示詞沿用期末專題，並補上「判斷紀律」：嚴格區分客觀事實與主觀立場、禁止過度腦補、只有明確批評／讚美／情緒或正面語氣配負面事件才算立場、理由用台灣繁體中文。中性句一律綠方 50%／藍方 50%，模型回 `ans:"中立"`、`conf:0.5`，頁面會顯示中立。

API 回覆會經過一致性檢查：`reason` 最後必須明確寫出「因此偏向綠方」或「因此偏向藍方」；若理由結論和 `ans` 相反，後端直接丟棄該回覆，回傳「答案和理由對不上，已不採用」，不把矛盾結果顯示給你。

前端把設定送到本機 `POST /api/classify_cloud`，由本機代理呼叫外部 API。API 模式會把你輸入的那句話送到你指定的供應商。金鑰只存在目前分頁的 JavaScript 記憶體，重新整理即消失；本機代理只在該次請求使用，不寫檔、不寫進 `server.log`，也不放進快取。金鑰不會出現在 API 回覆或錯誤訊息中（上游若回傳會遮蔽）。請不要把自己的金鑰貼進聊天或提交到 repo。

### 小型 BERT（基準線）

輸入一句發言，模型給出綠／藍與兩邊機率，再逐一遮字看分數變化。課程測試 3 個 seed 平均：反諷考卷 36 句 80%、金標 69 篇 66%、真人 150 句 5 折約 71%。

它對短句、否定與反諷很弱。實測「不支持沈伯洋」判綠 98%、「不支持蔣萬安」判藍 99%、「沈伯洋 爛死了」判綠 98%；這些輸出跟原始 `final_model` 完全一致，不是載錯權重或標籤反了。它只適合當基準線與對照組。

## 評測總表

| 模型 | 反諷考卷 36 句 | 金標 69 篇 | PTT 真人 150 句 |
|---|---|---|---|
| 本地 9B `qwen35-9b-stance`（LoRA 新版） | 28/36 = **77.8%** | 38/69 = **55.1%** | 98/150 = **65.3%** |
| 本地 9B `qwen35-9b-local`（舊版，可回退） | 21/36 = 58.3% | 47/69 = 68.1% | 87/150 = 58.0% |
| 小型 BERT 基準線（課程原結果） | 80% | 66% | 5 折約 71% |
| 雲端 DeepSeek 思考模式（課程原結果） | 97.2% | 69.6% | 92.0% |

## 外接知識庫

- 檔案：`entities.json`（人物、政黨、事件、詞彙共 19 筆，含別名、陣營、背景說明與優先序）
- 檢索：`kb_retriever.py` 用字串比對實體與別名，依優先序取前 6 筆，注入模型提示詞；檔案變更會依 mtime 自動重載，不必重訓
- 管理：頁面上方「打開知識庫」可搜尋、檢視全部詞條；判斷結果下方會列這次命中的詞條
- 要換路徑可用環境變數 `STANCE_KB_FILE` 指定
- API：`GET /api/kb` 回傳整份知識庫（詞條數、更新日、description）；`GET /api/llm_status` 回傳 Ollama 與模型是否已載入；`GET /api/health` 健康檢查

## 隱私與界線

- 伺服器只綁 `127.0.0.1`；API 模式只連你填的 Base URL；本地 9B 與小型 BERT 模式不連外網。
- 不記錄輸入文字；`server.log` 只記啟動、關閉與錯誤。
- 啟動器會把 Ollama 與 `qwen35-9b-stance:latest` 一起帶起來（預載進顯存，閒置 30 分鐘自動卸載）；BERT 走 CPU。
- 網頁右下有「用完，關掉小站」，會把伺服器停掉；下次雙擊捷徑會重新啟動。
- 沒有改動桌面原本的兩個聊天捷徑，也沒有更動期末專題原始資料夾。

## 檔案

- `app.py`：標準函式庫 HTTP 伺服器 + 小型 BERT 遮詞測試 + API 代理 + 本地 9B 端點 + 外接知識庫端點
- `launcher.pyw`：Windows 桌捷徑入口；帶起 Ollama、預載 9B，已啟動就只開網頁，否則背景啟動小站並在就緒後開瀏覽器
- `index.html`：單頁介面，無外部 CDN、可離線
- `entities.json`：外接知識庫（19 筆）；`kb_retriever.py`：零依賴檢索模組
- `stance-demo.ico`、`make_icon.py`：小站圖示
- `eval/qwen35_9b_results.json`：舊版 9B 的原始評測輸出
- `server.log`：只記服務狀態，不記輸入（執行時產生，不進版控）
- `model/`：小型 BERT 權重（從 Releases v1.0 下載，不進版控）
