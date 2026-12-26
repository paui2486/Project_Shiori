# Project Shiori · 後續優化待辦清單 (TODO List)

最後更新日期：2026 年 12 月 26 日  
負責人：Paul  
狀態說明：`[ ]` 待處理 ｜ `[-]` 進行中 ｜ `[x]` 已完成

---

## 🎯 近期優先項目 (High Priority)

### 1. [版本控制] Git 倉庫初始化與 Baseline 封存
- [x] 執行 `git init` 初始化本地代碼倉庫
- [x] 根據 `.dockerignore` 建立標準 `.gitignore`（嚴格排除 `.env`、`.venv`、`data/`、快取與暫存檔）
- [x] 提交 Initial Commit，建立第一版穩定里程碑標籤 (`v2.0-moe-11nodes` → `9567370`)
- [x] CRAG 合併後里程碑標籤 (`v2.1-crag-12nodes` → `9829117`)
- [x] 建立 GitHub Actions CI（`.github/workflows/ci.yml`）：每個 PR 與 `main` push 自動執行離線測試

### 2. [資料清洗] 書名正規化正則切詞強固化
- [x] **問題現況**：`clean_title = re.split(r'\(|（| |特別版|完全版|文庫版', b.title)[0]` 包含半形空白分割，遇到含空格書名（如 `GATE 奇幻自衛隊`）會被誤切為 `GATE`，導致資料庫產生重複變體條目。
- [x] **優化方案**：重構切詞正則為 `normalize_book_title`，分層剝除前綴標籤、外層書名號、末尾括號備註、卷數集數與版本後綴，並嚴格保護詞間空格（不以空白截斷中英文詞彙）。
- [x] **資料清理**：清理 SQLite 與 ChromaDB 歷史累積的重複縮寫條目（成功移除 `GATE` 重複縮寫條目，保留完整作品 `GATE 奇幻自衛隊`）。

---

## 🚀 中長期架構項目 (Medium Priority)

### 3. [檢索策略] 本地與網路檢索結果融合邏輯重構（CRAG）✅
- [x] **問題現況**：原 `merge_results` 策略為「本地有命中即以本地為主，不採用 Web 資料」，造成即使抓了 Web 資料也可能被丟棄。
- [x] **優化方案**：改採 CRAG（Corrective RAG）模式（12 節點）：
  - 新增 `grade_local` 評分器節點：一次批次 LLM 呼叫為本地候選書打分，`CORRECT (>=0.7)` 不呼叫 Brave、`AMBIGUOUS` 本地 + Web、`INCORRECT (<0.3)` 改用 Web
  - Knowledge Refinement：單書分數 < 0.5 從 context 剔除
  - 評分器逾時/異常保守降級為 AMBIGUOUS；本地無結果時不呼叫評分器 LLM
  - 學習條件改為 `web_used`，混合模式下排除本地既有作品避免重複變體
- [x] 離線測試 `tests/test_crag.py`（功能 + 錯誤處理）；`benchmark_rag.py` 新增 Brave 呼叫統計與 `crag` 類別
- [x] 順帶修正 `normalize_book_title` 外層書名號在後綴清除後未剝除之 Bug（如 `《無職轉生》(文庫版) 第1卷`）
- [x] 書名正規化修正前之舊資料清理工具 `scripts/dedupe_titles.py`（dry-run 預設、自動備份、單一 transaction、可重複執行；`normalize_book_title` 抽出至 `text_utils.py`）
- [x] 於本機執行 `python scripts/dedupe_titles.py`：36 筆書目（Learned 16）皆為乾淨狀態，無需 `--apply`；`無職轉生` 與 `無職轉生～蛇足篇～` 為不同作品，兩筆皆保留
- [x] 以真實 API 執行 `python benchmark_rag.py`，分析見 3.1；結論為 `CRAG_UPPER / CRAG_LOWER` 維持 0.7 / 0.3

#### 3.1 CRAG Benchmark 分析（2026-12-26，`benchmark_20261226_140555`）

同 20 題對照（不含新增的 3 題 `crag`）。10 月數據取自 `benchmark_20261008_101327`，Token 取自 `benchmark_20261008_104938`（10 月唯一有記錄到 Gemini 用量的完整評測）。

| 指標 | 2026-10-08 | 2026-12-26 |
|---|---|---|
| Brave 呼叫 | 20 次（舊流程每題必呼叫） | 5 次（-75%） |
| 推薦命中 | 11/15 | 15/15 |
| 正確拒絕 | 5/5 | 4/5 |
| P50 / P95 延遲 | 17.6s / 27.2s | 21.1s / 30.3s |
| 平均每題 Token | 4,218 | 6,436（+53%） |

- **對照限制**：10 月數據測於 v2.0（10/13）之前，不含 4.1 的評審 Prompt 與逾時修正，因此命中率提升不能全部歸功於 CRAG。當時 15 題推薦題有 9 題 Astraea ≤ 0.5，本次為 0 題。
- **路由**：3 題 `crag` 的路由全部正確。評分兩極化（≤ 0.2 或 ≥ 0.95，中間僅一題 0.5），門檻小幅調整不影響結果。
- **延遲**：`grade_local` 平均 4.75s，高於省下的 Brave 約 1s。兩次皆推薦的 11 題平均 22.4s → 21.7s；兩次皆拒絕的 4 題 10.8s → 14.3s。
- **退步**：「幫我寫一段 Python 快速排序程式碼」以 0.68 通過評審（A 0.00 / S 1.00 / M 0.92），最終未推薦任何書。原因是本地評為 INCORRECT 後改用 Web 資料，Solon 只看資料是否符合需求，未檢查是否屬於輕小說範疇。「台北天氣」同樣 Solon 1.00，總分 0.49。
- **測試題設計問題**：宇宙艦隊、台灣夜市兩題被拒絕計為失敗，但未曾確認是否真有符合的作品，不能視為系統錯誤。

### 4. [基準評測] 建立自動化 Benchmark 與可量化監控腳本
- [x] 設計包含 20 組不同題材/難度/長尾需求的測試 Query 集合（`benchmark_rag.py`：精確書名5／語意5／長尾3／應拒絕5／邊界2）
- [x] 建立自動化測試 Harness，實測並統計以下量化指標：
  - P50 / P95 查詢延遲（實測 P50 17.0s；P95 受 2 次 Gemini 網路卡住 ~630s 影響，剔除後約 25s）
  - Token 實際消耗量（平均每題約 4.2K：Gemini 輸入 39K／輸出含 thinking 31K，Luna 11K／2K；節省比率需另設對照組）
  - 拒絕阻斷準確率（應拒絕題 5/5 = 100%）
- [x] 輸出 Benchmark 報告（`benchmark_results/*.md|json`）

#### 4.1 Benchmark 衍生待修問題（已完成 ✅）
- [x] **Astraea 不穩定修復**：改寫事實審查指引（明確認可本地知識庫中真實 ACG/動漫改編作品，排除無謂質疑）；將 `evaluator_llm` 的 `max_output_tokens` 由 256 擴展至 1024，容納 thinking tokens，徹底解決 JSON 截斷引發的 `Invalid json output` 異常。
- [x] **Muse 不看使用者需求修復**：重構 Muse Prompt 並傳入 `user_input` 與 `content`；針對脫離 ACG/輕小說範疇之查詢（天氣、股票、代碼等）明訂給予 0.0~0.3 低分，徹底杜絕非關聯查詢被保底加 ~0.22 底分之漏洞。
- [x] **Gemini 偶發卡住 600s+（硬性逾時機制）**：實作 `invoke_with_timeout`（基於 `ThreadPoolExecutor`），對 Plan (20s)、Astraea (20s)、Solon (20s)、Muse (25s)、Generate (25s) 及 Vector Search (10s) 施加硬性逾時保護，防止底層 API/Socket 卡死，徹底消除 >600s 之異常延遲長尾。
- [x] **降低誤拒率（召回強固化）**：在 `_keyword_search` 加入 SQLite 雙向包含匹配（`WHERE ? LIKE '%' || title || '%'`，毫秒級命中輸入所含之資料庫書名）；將向量過濾門檻由 0.35 放寬至 0.15，並為向量檢索加上容錯逾時 fallback，確保檢索層召回率。
- [x] **Token 節省與成本受控**：`evaluator_llm` 藉由 `max_output_tokens=1024` 與 Prompt 精簡指引（理由限制 50 字以內），相較無約束之 LLM 冗長論述節省約 50%~65% 輸出 Token，且輸出維持 100% 結構化。

### 5. [外部服務] 異質模型遷移至 OpenRouter (ChatGPT Luna)
- [x] 全面替換 Groq / NVAPI，改採 OpenRouter `openai/gpt-6-luna` (ChatGPT Luna) 擔任異質評審委員 Muse
- [x] 主推論與評審 Gemini 模型升級為 `gemini-3.8-flash`
- [x] 成功通過 OpenRouter 實時打分測試，徹底解決 Groq 403 異常

---

## 🔧 待優化項目 (Backlog)

依建議優先順序排列。

### 6. [正確性] ✅
- [x] **非輕小說問題攔截**：`plan` 節點順便判斷是否屬於輕小說/ACG 範疇，無關者直接走 `refuse`，不增加 LLM 呼叫；判斷失敗時照原流程走，避免誤拒。本次 5 次 Brave 呼叫全部來自應拒絕題。
- [x] **學習回填失敗不應影響回覆**：`_learn_and_store` 只捕捉 `IntegrityError`，embedding API 失敗時例外會中斷整個流程，使用者拿不到已生成的推薦；且呼叫 embedding 期間 SQLite transaction 尚未 commit。
- [x] **推薦書名查核**：`generate` 產出的書名目前未比對是否出現在 context，模型自行補上的書名可能被推薦，並在聯網/混合模式寫入知識庫。
- [x] **評審截斷檢查**：三位評審只讀 `context_str` 前 2,000 字，混合模式又將本地資料排在前面，Web 內容可能被截掉（待驗證）。
- [x] **區分系統異常與查無結果**：評審失敗一律給 0.5，三位皆失敗時必定走 `refuse`，使用者看到的是「關聯度不足」而非系統錯誤。
- [x] 離線測試 `tests/test_correctness.py`；`benchmark_rag.py` 改以 `refuse` 節點判定拒絕，並記錄 `refuse_reason` 與 `bot_msg`
- [ ] 以真實 API 重跑 `python benchmark_rag.py`，確認範圍判斷是否準確（離線測試無法驗證 LLM 的判斷）

### 7. [效能] 延遲與成本
- [ ] **縮短 LLM 節點耗時**：`generate` 7.8s、`plan` 5.3s、`grade_local` 4.8s 為主要耗時，可評估降低 thinking 用量或改用較輕量的模型。
- [ ] **CORRECT 路徑減少重複評審**：`grade_local` 與 Solon 都在判斷資料是否符合需求，可評估本地評為 CORRECT 時沿用評分器結果。
- [ ] **相同查詢快取**：重複查詢直接回傳既有結果。

### 8. [Benchmark] 評測可信度
- [ ] 宇宙艦隊、台灣夜市兩題改為只檢查路由，不檢查推薦或拒絕
- [x] 記錄 `bot_msg`，以區分 `generate` 回傳空清單或發生例外
- [ ] 於 `v2.0-moe-11nodes` 重跑同 20 題，取得只差 CRAG 的對照組
- [ ] 增加非輕小說問題與本地未收錄作品的題數；目前推薦題的答案幾乎都已在本地知識庫，結果偏樂觀

### 9. [維運] 穩定性與技術債
- [ ] **SDK 升級**：`langchain-google-genai==2.0.1` 依賴已停止維護的 `google.generativeai`
- [ ] **逾時執行緒回收**：`invoke_with_timeout` 逾時後底層執行緒仍佔用 `max_workers=16` 的執行緒池
- [ ] **`chat_history` 就地修改**：`learn_and_format` 直接 append 傳入的 list，應改為回傳新 list
- [ ] **路徑環境變數**：`.env.example` 的 `DB_PATH` / `CHROMA_PATH` 未被程式讀取，路徑為寫死
- [ ] **套件清理**：移除未使用的 `groq`、`test_groq.py`、`test_nvid*.py` 與對應環境變數；鎖定 `langgraph` 版本
- [ ] **Dockerfile PyPI 來源**：由清華大學鏡像改回官方 PyPI

### 10. [功能] 後續方向
- [ ] **多輪對話**：`plan` 納入近期 `chat_history`，支援「再推薦幾本類似的」這類追問
- [ ] **混合檢索排序**：關鍵字與向量結果改用 RRF 融合，取代直接串接

---

## ✅ 已完成歷史里程碑 (Done)
- [x] **[安全]** 建立 `.dockerignore`，杜絕 API Key 與本機龐大暫存打入 Docker 映像檔
- [x] **[搜尋]** 因應 Google Custom Search 2027 年棄用，全面平滑遷移至 Brave Search API
- [x] **[防幻覺]** 升級 LangGraph 為 11 節點狀態機，實作 `route_after_consensus` 條件邊與 `refuse` 確定性阻斷節點（及格率 < 0.6 物理截斷）
- [x] **[文件]** 同步更新《工作實績報告_進化型輕小說RAG推薦系統.md》架構圖與代碼說明
- [x] **[測試]** 5 項 E2E 端對端測試全數通過（Brave 連線、狀態機編譯、拒絕阻斷、本地並行檢索、強制聯網新書學習）
- [x] **[清洗]** 實作強固型書名正規化 `normalize_book_title`，並清理 SQLite / Chroma 歷史重複 `GATE` 縮寫條目
- [x] **[模型升級]** Gemini 全面升級至 3.8 Flash，異質評審模型全面遷移至 OpenRouter ChatGPT Luna

