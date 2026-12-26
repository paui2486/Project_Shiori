import os, sqlite3, json, re, shutil, html, math
import requests
import pandas as pd
import concurrent.futures
from typing import List, Optional, Dict, Any, TypedDict, Annotated
import operator

from pydantic import BaseModel, Field
from dotenv import load_dotenv
import gradio as gr

# LangGraph
from langgraph.graph import StateGraph, START, END

# 載入 .env 檔案
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# --- 環境變數與硬體檢查 ---
if not os.getenv("GOOGLE_API_KEY") or not os.getenv("BRAVESEARCH_KEY"):
    print("⚠️ 警告: 請在 .env 檔案中設定 GOOGLE_API_KEY (Gemini) 與 BRAVESEARCH_KEY (Brave Search)")

if not os.getenv("openroute_KEY") and not os.getenv("OPENROUTER_API_KEY"):
    print("⚠️ 警告: 請在 .env 檔案中設定 openroute_KEY (OpenRouter)")

# 評審委員會共識門檻：低於此分數直接走拒絕路徑，不進入生成節點
CONSENSUS_THRESHOLD = 0.6

# --- CRAG (Corrective RAG) 本地檢索品質評級門檻 ---
# 以本地候選書的最高相關分數 max_score 判定評級：
#   max_score >= CRAG_UPPER          → CORRECT   (僅用本地，不呼叫 Brave)
#   CRAG_LOWER <= max_score < UPPER  → AMBIGUOUS (本地精煉結果 + Web 補強)
#   max_score <  CRAG_LOWER          → INCORRECT (捨棄本地，改用 Web)
CRAG_UPPER = 0.7
CRAG_LOWER = 0.3
CRAG_DOC_KEEP = 0.5          # Knowledge Refinement：單書分數 >= 此值才保留於 context
CRAG_GRADER_TIMEOUT = 15.0   # 評分器硬性逾時 (秒)

# --- 評審可讀取的 context 字數上限 ---
# 混合模式下為本地與 Web 各保留額度，避免 Web 資料被排在前面的本地資料擠掉；一方未用完時由另一方遞補
JUDGE_CONTEXT_LIMIT = 4000
JUDGE_LOCAL_LIMIT = 1500
JUDGE_WEB_LIMIT = JUDGE_CONTEXT_LIMIT - JUDGE_LOCAL_LIMIT

LEARN_EMBED_TIMEOUT = 10.0   # 學習回填時寫入向量庫的硬性逾時 (秒)

# --- 來源標籤與拒絕原因 ---
TAG_LOCAL, TAG_MIXED, TAG_WEB = "【本地知識庫】", "【混合模式】", "【聯網學習模式】"
REFUSE_OUT_OF_SCOPE = "out_of_scope"   # 問題與輕小說 / ACG 無關
REFUSE_LOW_SCORE = "low_score"         # 評審判定關聯度不足
REFUSE_SYSTEM_ERROR = "system_error"   # 評審或搜尋服務異常，無法得出可信結論

# CRAG 評級
GRADE_CORRECT, GRADE_AMBIGUOUS, GRADE_INCORRECT = "correct", "ambiguous", "incorrect"

# --- 以下開始是 AI 輕小說進化管理系統 ---

print("🚀 運行架構: 全雲端 API 混合專家模型 (無須本命顯卡)")

# 全局執行緒池與硬性逾時機制 (防止底層 API 或 Socket 無限卡死)
_GLOBAL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=16)

def invoke_with_timeout(runnable, input_data, timeout_seconds: float = 20.0):
    """
    透過 ThreadPoolExecutor 提供跨平台、硬性的調用超時保護。
    防止底層 API 函式庫或網路 Socket 卡死（避免發生 600s+ 掛起）。
    """
    future = _GLOBAL_EXECUTOR.submit(runnable.invoke, input_data)
    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(f"調用逾時（已超過硬性上限 {timeout_seconds} 秒）")

# 初始化資料庫 (若不存在則建立)
# --- [STEP 2] 模型初始化 ---
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash", 
    temperature=0.1,
    timeout=15,          # 超時限制 (秒)
    max_retries=2        # 重試限制，避免無止盡的重試導致 token 爆炸
)

# [升級] 為評估者特製的 LLM：適度擴展 max_output_tokens=1024 容納 thinking tokens，避免截斷導致 Invalid JSON
evaluator_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash", 
    temperature=0.1,
    timeout=10,
    max_retries=2,
    max_output_tokens=1024
)

from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage

# OpenRouter 設定 (使用 ChatGPT Luna: openai/gpt-6-luna)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "openai/gpt-6-luna"

def invoke_openrouter(prompt_val):
    """
    自定義 OpenRouter API 呼叫包裝器 (使用 ChatGPT Luna 模型)。
    
    使用原生 requests 呼叫 OpenRouter 相容介面，包裝為可與 LCEL 相容的形式。
    支援推論模型，並過濾推論標籤以確保 JSON 解析正常。
    """
    api_key = os.getenv("openroute_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("未設定 openroute_KEY")

    messages = [
        {"role": "system" if getattr(m, "type", "") == "system" else "user", "content": str(m.content)}
        for m in prompt_val.to_messages()
    ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/project-shiori",
        "X-Title": "Project Shiori Light Novel RAG"
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 2048
    }

    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=25)
    resp.raise_for_status()
    res_data = resp.json()
    raw_content = res_data["choices"][0]["message"].get("content") or ""
    clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
    return AIMessage(content=clean_content)

# 包裝為 LCEL 元件
openrouter_llm = RunnableLambda(invoke_openrouter)

print("正在初始化 Google Cloud Embedding 模型 (gemini-embedding-001)...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
print("✅ Google Embedding API 初始化完成！(純雲端架構，無須大內存)")

# --- 聯網搜尋：Brave Search API ---
# Google Custom Search JSON API 將於 2027/01/01 停止服務，改用 Brave Search。
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"

# 書名正規化與 HTML 清理：見 text_utils.py (re-export 以維持 main_graph.normalize_book_title 介面)
from text_utils import _strip_html, normalize_book_title, title_in_text, title_match_key  # noqa: E402,F401

def brave_search(query: str, count: int = 5, timeout: int = 10) -> str:
    """
    呼叫 Brave Web Search API，回傳整理後的純文字結果 (標題 / 摘要 / 連結)。
    - country=TW、search_lang=zh-hant：優先取得繁體中文的書訊與討論
    - extra_snippets=true：每筆結果附帶額外摘錄，提供 LLM 更多萃取素材
    """
    api_key = os.getenv("BRAVESEARCH_KEY")
    if not api_key:
        raise RuntimeError("未設定 BRAVESEARCH_KEY")

    resp = requests.get(
        BRAVE_SEARCH_URL,
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        params={
            "q": query,
            "count": count,
            "country": "TW",
            "search_lang": "zh-hant",
            "extra_snippets": "true",
        },
        timeout=timeout,
    )
    resp.raise_for_status()

    blocks = []
    for item in resp.json().get("web", {}).get("results", []):
        snippet = " ".join(filter(None, [item.get("description"), *item.get("extra_snippets", [])]))
        blocks.append(
            f"標題: {_strip_html(item.get('title', ''))}\n"
            f"摘要: {_strip_html(snippet)}\n"
            f"連結: {item.get('url', '')}"
        )
    return "\n\n".join(blocks)

# --- [STEP 3] Pydantic Models 定義 ---
class SearchPlan(BaseModel):
    normalized_query: str = Field(description="用於語義搜尋的關鍵字")
    potential_titles: List[str] = Field(description="提取的作品關鍵字")
    search_query_web: str = Field(description="Google 搜尋指令")
    is_in_scope: bool = Field(default=True, description="需求是否與輕小說、動漫、漫畫等 ACG 作品有關；不確定時填 true")

class RecommendedBook(BaseModel):
    title: str = Field(description="書名 (精簡版)")
    genre: str = Field(description="分類")
    summary: str = Field(description="劇情摘要")
    tags: str = Field(description="標籤")
    reason: str = Field(description="推薦理由")
    relevance_score: int = Field(description="相關度 (0-100)")

class FinalResponse(BaseModel):
    text_content: str = Field(description="回覆內容")
    recommendations: List[RecommendedBook] = Field(description="推薦列表")

class EvaluatorScore(BaseModel):
    score: float = Field(description="評分 (0.0 到 1.0 之間)")
    reason: str = Field(description="打分理由 (請簡短扼要，不超過 50 字)")

class DocGrade(BaseModel):
    title: str = Field(description="候選書名 (必須與候選資料中的 title 完全一致)")
    score: float = Field(description="該書與使用者需求的相關度 (0.0 到 1.0 之間)")
    reason: str = Field(description="評分理由 (不超過 30 字)")

class LocalGrades(BaseModel):
    grades: List[DocGrade] = Field(description="每一本候選書的相關度評分")

# --- [STEP 4A] LangGraph State 定義 ---
class RAGState(TypedDict):
    """
    LangGraph 狀態字典 (State Dictionary)。
    在整個 Graph 的節點流轉過程中，所有的資料傳遞與狀態更新都會存放在這裡。
    """
    # [輸入層] 存放使用者的原始請求與對話歷史
    user_input: str
    chat_history: List[List[str]]
    force_web_search: bool
    
    # [計畫層] 解析後的搜尋關鍵字與目標
    plan: Optional[Dict[str, Any]]
    
    # [檢索層] 並行 Agent 收集到的原始內容
    local_context: str
    web_context: str
    web_failed: bool  # Brave Search 是否呼叫失敗 (與「查無結果」區分)
    local_seen: set  # 紀錄本地已找到書名，供後續查重或決定是否需要聯網

    # [CRAG 評級層] 本地檢索品質評分結果，決定是否觸發 Web Search
    local_grade: str           # "correct" | "ambiguous" | "incorrect"
    local_grade_score: float   # 本地候選書最高相關分數 (max_score)
    local_grade_reason: str
    web_used: bool             # 最終 context 是否包含 Web 資料 (決定是否觸發學習回填)
    local_records: Dict[str, str]  # 書名 → 本地完整紀錄字串，供評分器精煉 context 使用

    # [整合層] 合併檢索結果後，供評審委員會審核的最終參考資料
    context_str: str
    source_tag: str  # 標示資料來源：【本地知識庫】/【混合模式】/【聯網學習模式】
    
    # [評審層] 混合專家模型 (MoE) 委員會的防呆打分結果
    eval_astraea_score: float  # 事實與幻覺審核 (Gemini)
    eval_astraea_reason: str
    eval_solon_score: float    # 邏輯與需求關聯 (Gemini)
    eval_solon_reason: str
    eval_muse_score: float     # 趣味性與可讀性 (OpenRouter - ChatGPT Luna)
    eval_muse_reason: str
    eval_astraea_failed: bool  # 評審是否因逾時/異常而未能給出有效分數 (此時分數以 0.5 代入)
    eval_solon_failed: bool
    eval_muse_failed: bool
    final_consensus_score: Optional[float] # 隊長 Gemini 加權後的最終共識分數 (未經評審即拒絕時為 None)
    refuse_reason: str  # "" | "out_of_scope" | "low_score" | "system_error"
    
    # [產出層] 最終要呈現給使用者的圖文/推薦清單
    bot_msg: str
    recommendations: List[Dict[str, Any]]

# --- [STEP 4B] 核心系統 (支援 LangGraph) ---
class LangGraphRAG:
    """
    基於 LangGraph 構建的多代理人 (Multi-Agent) 推薦引擎。
    包含：並行檢索 (Local + Web)、混合專家委員會 (GEMINI + OpenRouter ChatGPT Luna) 評審機制、以及自主演化學習系統。
    """
    def __init__(self):
        os.makedirs("data/db", exist_ok=True)
        os.makedirs("data/chroma", exist_ok=True)
        self.db_path = 'data/db/light_novel_offline.db'
        self.chroma_path = "data/chroma/ln_bge_index" 
        self.collection_name = "ln_precision_bge"

        self._setup_sql_db()
        self.vector_db = self._init_vector_db_incremental()
        self.graph = self._build_graph()

    def _setup_sql_db(self):
        """初始化實體 SQLite 資料庫，用於儲存輕小說結構化資料 (Title, Genre, Summary 等)"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS novels
                     (title TEXT PRIMARY KEY, genre TEXT, summary TEXT, tags TEXT, source TEXT)''')
        # [省略長串 base_data，僅塞入一筆確保運作]
        c.execute('INSERT OR IGNORE INTO novels (title, genre, summary, tags, source) VALUES (?,?,?,?,?)',
                  ("小書痴的下剋上", "異世界/職人魂/文化工業", "轉生少女為了讀書推動中世紀文明革命。", "職人魂, 文化", "Original"))
        conn.commit()
        conn.close()

    def _init_vector_db_incremental(self):
        """初始化 ChromaDB 向量資料庫，用於語意檢索與上下文比對"""
        vdb = Chroma(collection_name=self.collection_name, embedding_function=embeddings, persist_directory=self.chroma_path)
        
        # 確認現有 Chroma 中有哪些 document IDs
        existing_ids = set()
        vdb_data = vdb.get()
        if "ids" in vdb_data and vdb_data["ids"]:
            existing_ids = set(vdb_data["ids"])

        # 以 SQL 中的資料為主體進行對比
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('SELECT title, genre, summary, tags FROM novels')
        sql_rows = c.fetchall()
        conn.close()

        sql_ids = {r[0] for r in sql_rows}
        missing_ids = sql_ids - existing_ids

        if not missing_ids:
            print("✅ [LOG] 向量索引與 SQL 資料庫同步完成，無須新增資料。")
            return vdb

        print(f"🔄 [LOG] 發現 {len(missing_ids)} 筆新資料，開始增量向量化...")

        # 5. 只對缺失資料進行 Embedding
        docs_to_add = []
        ids_to_add = []

        for r in sql_rows:
            if r[0] in missing_ids:
                # 💡 Boosting: 增加書名權重
                searchable_text = f"書名: {r[0]}\n書名: {r[0]}\n摘要: {r[2]}\n標籤: {r[3]}"
                docs_to_add.append(Document(page_content=searchable_text, metadata={"title": r[0], "genre": r[1]}))
                ids_to_add.append(r[0])

        if docs_to_add:
            vdb.add_documents(docs_to_add, ids=ids_to_add)
            print(f"✅ [LOG] 成功寫入 {len(docs_to_add)} 筆向量索引。")

        return vdb

    def get_db_df(self):
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT title, genre, source, tags, summary FROM novels", conn)
        conn.close()
        return df

    def _keyword_search(self, potential_titles, raw_query: str = ""):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        found = []
        seen_titles = set()
        
        # 1. 雙向書名包含匹配（當使用者輸入中直接包含資料庫書名時立即精確命中）
        if raw_query:
            c.execute("SELECT title, genre, summary, tags FROM novels WHERE ? LIKE '%' || title || '%'", (raw_query,))
            for r in c.fetchall():
                if r[0] not in seen_titles:
                    seen_titles.add(r[0])
                    found.append(Document(page_content=f"書名: {r[0]}\n摘要: {r[2]}", metadata={"title": r[0]}))

        # 2. 針對計畫所提取的標題關鍵字進行模糊搜尋
        for t in potential_titles:
            if not t or len(t.strip()) == 0:
                continue
            q = f"%{t.strip()}%"
            c.execute("SELECT title, genre, summary, tags FROM novels WHERE title LIKE ? OR tags LIKE ?", (q, q))
            rows = c.fetchall()
            for r in rows:
                if r[0] not in seen_titles:
                    seen_titles.add(r[0])
                    found.append(Document(page_content=f"書名: {r[0]}\n摘要: {r[2]}", metadata={"title": r[0]}))
        conn.close()
        return found
        
    def get_local_db_records(self, titles):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        records = []
        for t in titles:
            c.execute("SELECT * FROM novels WHERE title = ?", (t,))
            row = c.fetchone()
            if row:
                records.append(str({"title": row[0], "genre": row[1], "summary": row[2], "tags": row[3]}))
        conn.close()
        return records

    def get_local_db_records_map(self, titles) -> Dict[str, str]:
        """與 get_local_db_records 相同，但回傳 {書名: 紀錄字串}，供 CRAG 評分後依書名精煉 context。"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        records = {}
        for t in titles:
            c.execute("SELECT title, genre, summary, tags FROM novels WHERE title = ?", (t,))
            row = c.fetchone()
            if row:
                records[row[0]] = str({"title": row[0], "genre": row[1], "summary": row[2], "tags": row[3]})
        conn.close()
        return records

    def _learn_and_store(self, books: List[RecommendedBook]):
        """
        [自主演化機制]
        將從網路上新發現、且相關度高的輕小說寫入本地 SQL 與 ChromaDB，
        讓系統的知識庫隨著被詢問的頻率不斷成長。
        """
        # 1. 先寫入並 commit SQLite：不在 transaction 內等待外部 embedding API
        docs = []
        conn = sqlite3.connect(self.db_path)
        try:
            for b in books:
                clean_title = normalize_book_title(b.title)
                if b.relevance_score < 40 or not clean_title:
                    continue
                try:
                    conn.execute('INSERT INTO novels (title, genre, summary, tags, source) VALUES (?,?,?,?,?)',
                                 (clean_title, b.genre, b.summary, b.tags, "Learned"))
                except sqlite3.IntegrityError:
                    continue  # 已存在
                search_text = f"書名: {clean_title}\n書名: {clean_title}\n摘要: {b.summary}"
                docs.append(Document(page_content=search_text, metadata={"title": clean_title}))
            conn.commit()
        finally:
            conn.close()

        # 2. 再寫入向量庫：失敗不影響已入庫的書目，下次啟動時由增量同步補建
        if docs:
            try:
                _GLOBAL_EXECUTOR.submit(
                    self.vector_db.add_documents, docs, ids=[d.metadata["title"] for d in docs]
                ).result(timeout=LEARN_EMBED_TIMEOUT)
            except Exception as e:
                print(f"--- [LOG] 向量寫入失敗或逾時 ({type(e).__name__}: {str(e)[:80]})，"
                      f"{len(docs)} 本書已存入 SQLite，向量將於下次啟動時補建 ---")
        return len(docs)

    # --- LangGraph Nodes (狀態機節點) ---
    def node_plan(self, state: RAGState):
        """
        [第一個節點] 需求分析與規劃。
        接收使用者的自然語言輸入，透過 LLM 解析出「正規化關鍵字」、「可能有用的書名陣列」以及「適合去 Google 的搜尋字串」。
        這能讓後續的 Local 與 Web Agent 搜尋更精準。
        """
        print(f"\n🚀 [LOG] [Node: Plan] 分析需求: '{state['user_input']}'")
        try:
            opt_parser = JsonOutputParser(pydantic_object=SearchPlan)
            opt_prompt = ChatPromptTemplate.from_template(
                "你是一個輕小說檢索專家。請分析使用者需求。\n"
                "同時判斷 is_in_scope：\n"
                "- 只要使用者可能在找輕小說、動漫、漫畫等作品，就填 true。設定荒謬、描述模糊，或只有一個題材詞（如「吸血鬼」）也填 true。\n"
                "- 只有明確與作品無關（如詢問天氣、股票、要求撰寫程式碼、無意義亂碼）才填 false。\n"
                "- 不確定時填 true。\n\n"
                "需求：{user_input}\n{format_instructions}"
            ).partial(format_instructions=opt_parser.get_format_instructions())
            plan = invoke_with_timeout(
                opt_prompt | llm | opt_parser, 
                {"user_input": state["user_input"]}, 
                timeout_seconds=20.0
            )
            print(f"--- [LOG] 搜尋計畫提取標題: {plan['potential_titles']} ---")
        except Exception as e:
            print(f"--- [LOG] Plan 分析失敗或逾時 ({e})，使用 Fallback 計畫 ---")
            # 發生解析錯誤時的 Fallback 機制
            plan = {"normalized_query": state["user_input"], "potential_titles": [], "search_query_web": state["user_input"]}
        return {
            "plan": plan, "recommendations": [], "local_context": "", "web_context": "",
            "local_seen": set(), "local_records": {},
            "local_grade": "", "local_grade_score": 0.0, "local_grade_reason": "", "web_used": False,
            # 提前拒絕時不會經過 merge / 評審節點，後續節點仍會讀取以下欄位，故先給初始值
            "web_failed": False, "context_str": "", "source_tag": "",
            "final_consensus_score": None, "refuse_reason": "",
        }

    def node_local_agent(self, state: RAGState):
        """
        [並行節點] 本地知識庫檢索 Agent。
        使用 Hybrid Search (混合檢索) 策略：
        1. 針對提取出的書名進行關聯 SQL 關鍵字模糊搜尋 (精準捕捉特定書名)。
        2. 針對語意需求進行 BGE-M3 向量相似度搜尋 (捕捉劇情概念相同的書籍)。
        """
        plan = state["plan"]
        raw_query = state.get("user_input", "")
        print(f"🚀 [LOG] [Node: Local Agent] 執行本地庫檢索")
        context_str = ""
        seen = set()
        
        kw_results = self._keyword_search(plan["potential_titles"], raw_query=raw_query)
        try:
            vec_future = _GLOBAL_EXECUTOR.submit(
                self.vector_db.similarity_search_with_relevance_scores, 
                plan["normalized_query"], 
                k=4
            )
            vec_results_with_score = vec_future.result(timeout=10.0)
            vec_results = [d[0] for d in vec_results_with_score if d[1] > 0.15]
        except Exception as e:
            print(f"--- [LOG] 向量檢索失敗或逾時 ({e})，僅採用關鍵字檢索結果 ---")
            vec_results = []
        
        all_docs = kw_results + vec_results
        for doc in all_docs:
            seen.add(doc.metadata['title'])
            
        records_map = {}
        if seen:
            records_map = self.get_local_db_records_map(list(seen))
            context_str = "\n".join(records_map.values())
            print(f"--- [LOG] 本地 Agent 發現資料: {seen} ---")
        else:
            print("--- [LOG] 本地 Agent 未發現任何資料 ---")

        return {"local_context": context_str, "local_seen": seen, "local_records": records_map}

    def node_web_agent(self, state: RAGState):
        """
        [並行節點] 網路搜尋 Agent。
        透過 Brave Search API 去網路上抓取最新的輕小說推薦或討論文章。
        """
        plan = state["plan"]
        print(f"🚀 [LOG] [Node: Web Agent] 執行 Brave Search: {plan['search_query_web']}")
        context_str = ""
        failed = False
        try:
            context_str = brave_search(plan["search_query_web"])
        except Exception as e:
            failed = True
            print(f"--- [LOG] Brave Search 失敗: {e} ---")
            
        return {"web_context": context_str, "web_failed": failed}

    def node_grade_local(self, state: RAGState):
        """
        [CRAG 評分節點] 本地檢索品質評分器 (Retrieval Evaluator)。
        以一次批次 LLM 呼叫為每本本地候選書打相關度分數，依最高分決定評級：
          - CORRECT   : 本地足以回答 → 不呼叫 Brave，節省配額
          - AMBIGUOUS : 本地部分相關 → 保留精煉後本地資料並以 Web 補強
          - INCORRECT : 本地不相關   → 捨棄本地，改用 Web
        同時執行 Knowledge Refinement：剔除分數 < CRAG_DOC_KEEP 的雜訊候選。
        評分器逾時或輸出異常時保守降級為 AMBIGUOUS（寧可多查一次網路，也不漏掉新書）。
        """
        print(f"🧪 [LOG] [Node: Grade Local] 進行 CRAG 本地檢索品質評級")
        records = state.get("local_records") or {}

        # 本地完全無結果：無需呼叫 LLM，直接判定 INCORRECT
        if not records:
            print("--- [LOG] 本地無候選資料，評級=INCORRECT (略過評分器 LLM 呼叫) ---")
            return {"local_grade": GRADE_INCORRECT, "local_grade_score": 0.0,
                    "local_grade_reason": "本地無候選資料", "local_context": ""}

        parser = JsonOutputParser(pydantic_object=LocalGrades)
        prompt = ChatPromptTemplate.from_template(
            "你是輕小說檢索品質評分員，負責判斷「本地知識庫」檢索到的每一本候選書，與使用者需求的相關程度。\n"
            "評分指引：\n"
            "1. 候選書即為使用者指名的作品，或劇情/題材/設定高度吻合需求：0.8 ~ 1.0。\n"
            "2. 部分元素相符（如題材類似但核心設定不同）：0.4 ~ 0.7。\n"
            "3. 與需求無關，或需求本身與輕小說/ACG 無關：0.0 ~ 0.3。\n"
            "4. 必須為每一本候選書各輸出一筆評分，title 須與候選資料中的 title 完全一致；理由 30 字以內。\n\n"
            "使用者需求：{user_input}\n候選資料：\n{content}\n\n{format_instructions}"
        ).partial(format_instructions=parser.get_format_instructions())

        try:
            res = invoke_with_timeout(
                prompt | evaluator_llm | parser,
                {"user_input": state["user_input"], "content": "\n".join(records.values())[:3000]},
                timeout_seconds=CRAG_GRADER_TIMEOUT,
            )
            if isinstance(res, list):  # 容錯：LLM 直接回傳 list
                res = {"grades": res}
            if not isinstance(res, dict):
                raise ValueError(f"評分器輸出格式錯誤: {type(res).__name__}")

            doc_scores = {}
            for g in res.get("grades") or []:
                if not isinstance(g, dict):
                    continue
                title = str(g.get("title", "")).strip()
                if title not in records:
                    print(f"--- [LOG] 評分器回傳未知書名 '{title}'，忽略 ---")
                    continue
                try:
                    score = min(max(float(g.get("score", 0.0)), 0.0), 1.0)  # clamp 至 [0, 1]
                except (TypeError, ValueError):
                    continue
                doc_scores[title] = max(score, doc_scores.get(title, 0.0))

            if not doc_scores:
                raise ValueError("評分器未產出任何有效評分")
        except Exception as e:
            print(f"--- [LOG] 評分器失敗或逾時 ({str(e)[:80]})，保守降級為 AMBIGUOUS，保留全部本地資料 ---")
            return {"local_grade": GRADE_AMBIGUOUS, "local_grade_score": 0.5,
                    "local_grade_reason": f"評分器異常: {str(e)[:50]}",
                    "local_context": "\n".join(records.values())}

        max_score = max(doc_scores.values())
        if max_score >= CRAG_UPPER:
            grade = GRADE_CORRECT
        elif max_score >= CRAG_LOWER:
            grade = GRADE_AMBIGUOUS
        else:
            grade = GRADE_INCORRECT

        kept = [t for t, sc in doc_scores.items() if sc >= CRAG_DOC_KEEP]
        dropped = [t for t in records if t not in kept]
        refined_context = "\n".join(records[t] for t in kept)
        print(f"--- [LOG] 評級={grade.upper()} (max={max_score:.2f}) | 各書分數: {doc_scores} ---")
        print(f"--- [LOG] Knowledge Refinement 保留: {kept} | 剔除: {dropped} ---")

        return {"local_grade": grade, "local_grade_score": max_score,
                "local_grade_reason": f"max={max_score:.2f}, 保留 {len(kept)}/{len(records)} 本",
                "local_context": refined_context}

    def route_after_grade(self, state: RAGState):
        """
        [條件路由] CRAG 評級決定是否觸發 Web Search。
        CORRECT 直接進入整合節點，完全不呼叫 Brave；其餘評級交給 web_agent 補強或替代。
        """
        if state.get("local_grade") == GRADE_CORRECT:
            return "merge_results"
        return "web_agent"

    def node_merge_results(self, state: RAGState):
        """
        [整合節點] 依 CRAG 評級組合最終 context：
        1. 強制聯網           → 僅 Web          【聯網學習模式】
        2. CORRECT            → 精煉後本地      【本地知識庫】
        3. AMBIGUOUS          → 本地 + Web      【混合模式】
        4. INCORRECT / 其他   → 僅 Web          【聯網學習模式】
        """
        print(f"🚀 [LOG] [Node: Merge Results] 整合檢索結果")
        force_web = state.get("force_web_search", False)
        grade = state.get("local_grade", "")
        local_context = state.get("local_context", "") or ""
        web_context = state.get("web_context", "") or ""

        if force_web:
            print("--- [LOG] 決策: 因強制聯網，僅使用 Web Agent 的資料 ---")
            final_context, source_tag, web_used = web_context, TAG_WEB, True
        elif grade == GRADE_CORRECT:
            print("--- [LOG] 決策: CRAG=CORRECT，僅使用精煉後本地資料 (未呼叫 Brave) ---")
            final_context, source_tag, web_used = local_context, TAG_LOCAL, False
        elif grade == GRADE_AMBIGUOUS and local_context:
            print("--- [LOG] 決策: CRAG=AMBIGUOUS，融合本地與 Web 資料 ---")
            final_context = f"[本地知識庫資料]\n{local_context}\n\n[聯網搜尋資料]\n{web_context}"
            source_tag, web_used = TAG_MIXED, True
        else:
            print(f"--- [LOG] 決策: CRAG={grade.upper() or 'N/A'}，使用 Web Agent 的資料 ---")
            final_context, source_tag, web_used = web_context, TAG_WEB, True

        return {"context_str": final_context, "source_tag": source_tag, "web_used": web_used}

    def route_after_plan(self, state: RAGState):
        """
        [條件路由] 計畫節點後的分流。
        CRAG 模式下不再並行呼叫 Web：一般查詢先走本地檢索，經評分器判定後才決定是否聯網；
        強制聯網則直接走 web_agent。與輕小說 / ACG 無關的問題直接拒絕，不耗用檢索與評審。
        """
        if state["force_web_search"]:
            return "web_agent"
        if self._is_out_of_scope(state):
            print("--- [LOG] 決策: 需求與輕小說/ACG 無關，直接拒絕 (未檢索、未評審) ---")
            return "refuse"
        return "local_agent"

    @staticmethod
    def _is_out_of_scope(state: RAGState) -> bool:
        """
        只有 plan 明確回傳 false 才視為無關；欄位缺漏、型別異常或 plan 失敗時一律放行，避免誤拒。
        強制聯網時略過攔截，讓被誤判的使用者仍有路可走 (由 Solon / Muse 把關)。
        """
        if state.get("force_web_search"):
            return False
        flag = (state.get("plan") or {}).get("is_in_scope", True)
        return flag is False or (isinstance(flag, str) and flag.strip().lower() == "false")

    @staticmethod
    def _judge_context(state: RAGState) -> str:
        """組合評審可讀取的 context；混合模式下確保本地與 Web 資料都看得到。"""
        if state.get("source_tag") != TAG_MIXED:
            return state["context_str"][:JUDGE_CONTEXT_LIMIT]
        local, web = state.get("local_context") or "", state.get("web_context") or ""
        local_part = local[:max(JUDGE_LOCAL_LIMIT, JUDGE_CONTEXT_LIMIT - len(web))]
        web_part = web[:max(JUDGE_WEB_LIMIT, JUDGE_CONTEXT_LIMIT - len(local))]
        return f"[本地知識庫資料]\n{local_part}\n\n[聯網搜尋資料]\n{web_part}"

    @staticmethod
    def _eval_result(name: str, res) -> Dict[str, Any]:
        """解析評審輸出；沒有有效分數時拋出例外，由各節點視為評審失敗處理。"""
        if isinstance(res, list) and res:
            res = res[0]
        if not isinstance(res, dict):
            raise ValueError("評審輸出格式錯誤")
        score = float(res["score"])
        if not math.isfinite(score):
            raise ValueError(f"評審分數無效: {score}")
        return {f"eval_{name}_score": min(max(score, 0.0), 1.0),
                f"eval_{name}_reason": str(res.get("reason", "")), f"eval_{name}_failed": False}

    @staticmethod
    def _eval_failure(name: str, e: Exception) -> Dict[str, Any]:
        print(f"--- [LOG] {name.capitalize()} 評分失敗 (Timeout/Error): {e} ---")
        return {f"eval_{name}_score": 0.5, f"eval_{name}_reason": f"系統異常: {str(e)[:50]}",
                f"eval_{name}_failed": True}

    # --- [新增] 評審委員會節點們 (Mixture of Experts - MoE 架構) ---
    def node_eval_astraea(self, state: RAGState):
        """
        [評審委員會] 事實查核專家 Astraea (由 Gemini 擔任)。
        負責檢驗檢索到的資料是否為真實存在的輕小說，以及資料內容是否有 LLM 幻覺產生。
        """
        print(f"⚖️  [LOG] [Node: Astraea] 進行事實與可靠度審查")
        parser = JsonOutputParser(pydantic_object=EvaluatorScore)
        prompt = ChatPromptTemplate.from_template(
            "你是事實查核專家 Astraea，負責對檢索到的輕小說候選資料進行「真實性與是否存在幻覺」查核。\n"
            "評分指引：\n"
            "1. 檢索資料大多源自本地資料庫與搜尋引擎。只要檢索資料中包含真實存在、確有其作的輕小說或動漫改編作品（未見惡意捏造或荒謬幻覺），即代表事實真實，應給予高分 (0.7 ~ 1.0)。\n"
            "2. 只有在檢索資料完全為空、胡言亂語、或內容明顯捏造不存在之事物時，才給予低分 (< 0.6)。\n"
            "3. 請輸出簡要理由（50字以內）與評分。\n\n"
            "檢索資料：\n{content}\n\n{format_instructions}"
        ).partial(format_instructions=parser.get_format_instructions())
        
        try:
            res = invoke_with_timeout(
                prompt | evaluator_llm | parser, 
                {"content": self._judge_context(state)}, 
                timeout_seconds=20.0
            )
            return self._eval_result("astraea", res)
        except Exception as e:
            return self._eval_failure("astraea", e)

    def node_eval_solon(self, state: RAGState):
        """
        [評審委員會] 邏輯審查專家 Solon (由 Gemini 擔任)。
        負責核對推薦資料的「標籤與內容」是否真的符合使用者的「原始需求」，嚴防答非所問。
        """
        print(f"🏛️  [LOG] [Node: Solon] 進行邏輯與需求關聯審查")
        parser = JsonOutputParser(pydantic_object=EvaluatorScore)
        prompt = ChatPromptTemplate.from_template(
            "你是邏輯審查專家 Solon，負責審查檢索到的輕小說候選資料是否符合使用者的「原始需求邏輯」。\n"
            "評分指引：\n"
            "1. 只要檢索資料中包含至少一部能確切或高度符合使用者核心需求的作品（即使同時包含其他僅部分相關或泛泛相關的候選作品），即代表檢索成功，應給予及格以上高分 (0.7 ~ 1.0)。\n"
            "2. 只有在檢索出的所有作品皆答非所問、完全無法滿足使用者需求時，才給予低分 (< 0.6)。\n"
            "3. 若需求本身與輕小說/ACG 作品無關（例如詢問天氣、股票、要求撰寫程式碼、無意義亂碼），即使檢索資料能回答該問題，也必須給予低分 (0.0 ~ 0.3)。\n"
            "4. 請輸出簡要理由（50字以內）與評分。\n\n"
            "需求：{user_input}\n檢索資料：\n{content}\n\n{format_instructions}"
        ).partial(format_instructions=parser.get_format_instructions())
        
        try:
            res = invoke_with_timeout(
                prompt | evaluator_llm | parser, 
                {
                    "user_input": state["user_input"], 
                    "content": self._judge_context(state)
                },
                timeout_seconds=20.0
            )
            return self._eval_result("solon", res)
        except Exception as e:
            return self._eval_failure("solon", e)

    def node_eval_muse(self, state: RAGState):
        """
        [評審委員會] 趣味與創意專家 Muse (由 OpenRouter ChatGPT Luna 擔任)。
        測試異質模型架構，由推論能力極強的 ChatGPT Luna 模型負責點評作品的吸引力與讀者共鳴度。
        """
        print(f"🎭 [LOG] [Node: Muse] 進行趣味性與可讀性審查 (Powered by OpenRouter ChatGPT Luna)")
        parser = JsonOutputParser(pydantic_object=EvaluatorScore)
        prompt = ChatPromptTemplate.from_template(
            "你是創意與可讀性評審 Muse，負責評估推薦作品是否兼具趣味性，以及能否滿足該讀者的閱讀期待。\n"
            "評分指引：\n"
            "1. 審視候選作品對使用者需求（{user_input}）的吸引力與共鳴度。\n"
            "2. 若使用者需求完全脫離輕小說/ACG範疇（例如詢問天氣、股票、編寫程式碼、無意義亂碼等），候選作品對其毫無意義且答非所問，請給予低分 (0.0 ~ 0.3)。\n"
            "3. 若候選作品具備創意、劇情吸引人，且能切合該使用者的閱讀喜好，請給予高分 (0.7 ~ 1.0)。\n"
            "4. 請輸出簡要理由（50字以內）與評分。\n\n"
            "使用者需求：{user_input}\n檢索資料：\n{content}\n\n{format_instructions}"
        ).partial(format_instructions=parser.get_format_instructions())
        
        try:
            # 將 evaluator 抽換為 OpenRouter ChatGPT Luna，並傳入 user_input 以便判定讀者需求相關度
            res = invoke_with_timeout(
                prompt | openrouter_llm | parser, 
                {
                    "user_input": state["user_input"],
                    "content": self._judge_context(state)
                },
                timeout_seconds=25.0
            )
            return self._eval_result("muse", res)
        except Exception as e:
            return self._eval_failure("muse", e)

    @staticmethod
    def _weighted_score(astraea: float, solon: float, muse: float) -> float:
        return (astraea * 0.3) + (solon * 0.4) + (muse * 0.3)

    def node_gemini_consolidate(self, state: RAGState):
        """
        [總評審/收斂節點] Gemini 隊長結算。
        收集 Astraea、Solon、Muse 三位專家的打分並進行加權計算。
        這是系統的「最終防呆機制」：若共識分數過低，後續由 route_after_consensus 導向 refuse 節點，
        完全不經過 generate，防止 LLM 憑自身記憶胡謅推薦。
        """
        a_score = state.get("eval_astraea_score", 0.5)
        s_score = state.get("eval_solon_score", 0.5)
        m_score = state.get("eval_muse_score", 0.5)
        
        # 加權公式設定 Gemini (Lead): 注重邏輯(40%)，事實(30%)，趣味(30%)
        final_score = self._weighted_score(a_score, s_score, m_score)
        print(f"👑 [LOG] [Node: Gemini] 委員會結算: Astraea({a_score}) | Solon({s_score}) | Muse({m_score}) => 最終共識分數: {final_score:.2f}")
        
        context_str = state["context_str"]
        
        eval_summary = (
            f"\n\n[評審委員會共識分數: {final_score:.2f}]\n"
            f"- Astraea 查核 (30%): {a_score} ({state.get('eval_astraea_reason','')})\n"
            f"- Solon 審查 (40%): {s_score} ({state.get('eval_solon_reason','')})\n"
            f"- Muse 評估 (30%): {m_score} ({state.get('eval_muse_reason','')})\n"
        )
        
        if final_score < CONSENSUS_THRESHOLD:
            print(f"--- [LOG] 裁決: 分數過低 (<{CONSENSUS_THRESHOLD})，導向拒絕路徑，不進入生成節點 ---")
        else:
            # 放進 context 讓最後生成節點能偶爾參考或附帶說明
            context_str += eval_summary

        return {"final_consensus_score": final_score, "context_str": context_str}

    def route_after_consensus(self, state: RAGState):
        """
        [條件路由 (Conditional Edge)] 依共識分數決定流向。
        不及格時直接走 refuse，LLM 完全沒有機會在被否決後仍產生推薦。
        """
        if state["final_consensus_score"] < CONSENSUS_THRESHOLD:
            return "refuse"
        return "generate"

    def node_refuse(self, state: RAGState):
        """
        [拒絕節點] 確定性 (deterministic) 的拒絕回覆，不呼叫任何 LLM。
        recommendations 固定為空，因此後續 learn_and_format 也不會將任何資料寫入知識庫。
        """
        score = state.get("final_consensus_score")
        if self._is_out_of_scope(state):
            reason = REFUSE_OUT_OF_SCOPE
            bot_msg = (
                "抱歉，我只能協助推薦輕小說與相關 ACG 作品，這個問題看起來不在範圍內。\n"
                "如果您是在找作品，請補充題材、角色或劇情關鍵字，或勾選「🌐 強制聯網搜尋」再試一次。"
            )
        elif self._refusal_is_inconclusive(state):
            reason = REFUSE_SYSTEM_ERROR
            bot_msg = "抱歉，評審或搜尋服務暫時異常，這次無法完成推薦。這不代表沒有符合的作品，請稍後再試一次。"
        else:
            reason = REFUSE_LOW_SCORE
            bot_msg = (
                f"抱歉，評審委員會判定目前檢索到的資料與您的需求關聯度不足（共識分數 {score:.2f}），"
                "為避免推薦不準確的作品，本次不提供推薦。\n"
                "建議換個描述方式（例如補充題材、角色或劇情關鍵字），或勾選「🌐 強制聯網搜尋」再試一次。"
            )
        score_text = "未評分" if score is None else f"{score:.2f}"
        print(f"🚫 [LOG] [Node: Refuse] 拒絕推薦 (原因: {reason}，共識分數: {score_text})")
        return {"bot_msg": bot_msg, "recommendations": [], "refuse_reason": reason}

    def _refusal_is_inconclusive(self, state: RAGState) -> bool:
        """
        判斷拒絕是否源自系統異常：
        1. Brave 失敗且沒有任何本地資料可評；
        2. 失敗的評審若改給滿分就會及格，代表結果取決於故障，而非真的不相關。
        """
        if state.get("web_failed") and not (state.get("local_context") or "").strip():
            return True
        names = ("astraea", "solon", "muse")
        failed = [n for n in names if state.get(f"eval_{n}_failed")]
        if not failed:
            return False
        best = [1.0 if n in failed else state.get(f"eval_{n}_score", 0.0) for n in names]
        return self._weighted_score(*best) >= CONSENSUS_THRESHOLD

    @staticmethod
    def _clean_recommendation(raw) -> Optional[Dict[str, Any]]:
        """整理 LLM 輸出的單本推薦，容忍缺漏欄位；沒有書名者回傳 None。"""
        if not isinstance(raw, dict) or not str(raw.get("title") or "").strip():
            return None

        def text(field):
            v = raw.get(field)
            return ", ".join(map(str, v)) if isinstance(v, list) else str(v or "").strip()

        m = re.search(r"\d+(?:\.\d+)?", str(raw.get("relevance_score")))
        return {"title": str(raw["title"]).strip(),
                **{f: text(f) for f in ("genre", "summary", "tags", "reason")},
                "relevance_score": min(int(float(m.group())), 100) if m else None}

    def _verify_recommendations(self, state: RAGState, books: List[Dict[str, Any]]):
        """
        [書名查核] 確認推薦書名確實出現在原始檢索資料，回傳 (保留清單, 移除書名)。
        只比對 local_context / web_context，不使用 context_str：後者附有評審理由，同為 LLM 產生的文字。
          - 本地模式：查不到即移除
          - 聯網/混合模式：查不到仍保留但標記 verified=False (可能是網頁只寫原文書名)，且不寫入知識庫
        """
        local, web = state.get("local_context") or "", state.get("web_context") or ""
        evidence = f"{local}\n{web}"
        local_titles = {title_match_key(t): t for t, rec in (state.get("local_records") or {}).items() if rec in local}
        kept, removed, seen = [], [], set()
        for b in books:
            title = normalize_book_title(b["title"])
            # LLM 可能為本地書名補上副標題 (如「小書痴的下剋上～…～」)，以本地書名為準
            head = re.split(r"[～~:：—]", title, maxsplit=1)[0]
            verified = title_in_text(title, evidence)
            if not verified and title_match_key(head) in local_titles:
                b, verified = {**b, "title": local_titles[title_match_key(head)]}, True
            if not verified and not state.get("web_used"):
                removed.append(b["title"])
                continue
            key = title_match_key(b["title"])
            if key in seen:
                continue
            seen.add(key)
            kept.append({**b, "verified": verified})
        unverified = [b["title"] for b in kept if not b["verified"]]
        print(f"--- [LOG] 書名查核: 保留 {len(kept)} 本 | 移除: {removed} | 標示未查核: {unverified} ---")
        return kept, removed

    def node_generate(self, state: RAGState):
        """
        [輸出節點] 生成最終對話內容給使用者。
        若先前的防呆機制發送了警告，這裡的 LLM 就會順順地致歉並表示找不到合適的書。
        否則將順利輸出精美的 Markdown 格式清單。
        """
        print(f"🚀 [LOG] [Node: Generate] 生成最終回覆")
        final_parser = JsonOutputParser(pydantic_object=FinalResponse)
        final_prompt = ChatPromptTemplate.from_template(
            "你是資深輕小說推薦員。請根據資料與需求進行推薦。\n"
            "🔴 重要原則：\n"
            "1. 若【資料】中包含使用者查詢的「確切作品」或「高度相關作品」，**必須**將其放在推薦列表的第一位。\n"
            "2. 相關度低於 20% 不要推薦。\n\n"
            "資料：{content}\n需求：{user_input}\n{format_instructions}"
        ).partial(format_instructions=final_parser.get_format_instructions())

        try:
            res = invoke_with_timeout(
                final_prompt | llm | final_parser,
                {
                    "content": state["context_str"], 
                    "user_input": state["user_input"]
                },
                timeout_seconds=25.0
            )
            
            books = [b for b in map(self._clean_recommendation, res.get("recommendations") or []) if b]
            books, removed = self._verify_recommendations(state, books)
            if not books:
                bot_msg = "抱歉，目前的資料庫與聯網搜尋中找不到足夠相關的作品。"
                return {"bot_msg": bot_msg, "recommendations": []}
            intro = str(res.get("text_content") or "").strip()
            if removed or not intro:
                intro = "以下是根據檢索資料整理的推薦："  # 原文字可能提到已移除的書，改用固定內容
            return {"bot_msg": intro, "recommendations": books}
        except Exception as e:
            print(f"--- [LOG] 生成失敗或逾時 ({type(e).__name__}: {e}) ---")
            return {"bot_msg": "抱歉，產生推薦時發生異常，請稍後再試一次。", "recommendations": []}

    def node_learn_and_format(self, state: RAGState):
        """
        [結尾節點] 學習與記憶。
        如果是從外部聯網抓回來的新鮮資料，且推薦給使用者了，
        就把這筆資料寫入本地的 SQLite 與 ChromaDB 裡面儲存起來，達成系統自主演化的目標。
        """
        print(f"🚀 [LOG] [Node: Learn & Format] 整理回覆並儲存學習成果")
        bot_msg = state["bot_msg"]
        source_tag = state["source_tag"]
        recommendations = state["recommendations"]
        
        # 只要最終 context 含 Web 資料 (聯網/混合模式) 即觸發學習；已存在本地的書會被主鍵擋下
        if recommendations and state.get("web_used", False):
            # 混合模式下推薦可能包含本地既有作品 (書名寫法略異)，先排除以免產生重複變體條目
            local_norm = {normalize_book_title(t) for t in (state.get("local_records") or {})}
            # 只學習書名查核通過且摘要、相關度齊全的作品
            to_learn = [RecommendedBook(**b) for b in recommendations
                        if b.get("verified") and b["summary"] and b["relevance_score"] is not None
                        and normalize_book_title(b["title"]) not in local_norm]
            count = 0
            try:
                count = self._learn_and_store(to_learn) if to_learn else 0
            except Exception as e:
                print(f"--- [LOG] 學習回填失敗 ({type(e).__name__}: {str(e)[:80]})，不影響本次推薦 ---")
            if count > 0: source_tag += f" (已習得 {count} 本新書)"
            
        if recommendations:
            full_msg = f"{source_tag} {bot_msg}\n\n### 📚 推薦列表\n"
            for b in recommendations:
                score = "" if b["relevance_score"] is None else f" ({b['relevance_score']}%)"
                mark = "" if b.get("verified") else " ⚠️ 未能於來源中查核"
                full_msg += f"- **{b['title']}**{score}{mark}\n  > *{b['genre']}* | {b['reason']}\n"
        else:
            full_msg = bot_msg

        chat_history = state["chat_history"]
        chat_history.append([state["user_input"], full_msg])
        
        return {"chat_history": chat_history, "bot_msg": full_msg}

    # --- 建立 LangGraph State Machine ---
    def _build_graph(self):
        """
        [核心神經中樞] 編譯並宣告 LangGraph 狀態機的所有節點 (Nodes) 與邊界 (Edges)。
        定義了整個系統的工作流：計畫 -> 本地檢索 -> CRAG 評級 -> (視需要聯網) -> 整合 -> (並行審核) -> 裁決 -> 生成 -> 學習。
        """
        builder = StateGraph(RAGState)
        builder.add_node("plan", self.node_plan)
        builder.add_node("local_agent", self.node_local_agent)
        builder.add_node("web_agent", self.node_web_agent)
        builder.add_node("grade_local", self.node_grade_local)
        builder.add_node("merge_results", self.node_merge_results)
        
        # [新增] 評審委員會與隊長裁決
        builder.add_node("eval_astraea", self.node_eval_astraea)
        builder.add_node("eval_solon", self.node_eval_solon)
        builder.add_node("eval_muse", self.node_eval_muse)
        builder.add_node("gemini_consolidate", self.node_gemini_consolidate)
        
        builder.add_node("generate", self.node_generate)
        builder.add_node("refuse", self.node_refuse)
        builder.add_node("learn_and_format", self.node_learn_and_format)

        # 1. 起點 -> Plan
        builder.add_edge(START, "plan")
        
        # 2. Plan -> [條件路由] 一般查詢走 Local Agent；強制聯網直接走 Web Agent；無關問題直接拒絕
        builder.add_conditional_edges(
            "plan", 
            self.route_after_plan, 
            ["local_agent", "web_agent", "refuse"]
        )
        
        # 3. [CRAG] Local Agent -> 評分器 -> CORRECT 直達 Merge；AMBIGUOUS / INCORRECT 觸發 Web Agent
        builder.add_edge("local_agent", "grade_local")
        builder.add_conditional_edges(
            "grade_local",
            self.route_after_grade,
            ["merge_results", "web_agent"]
        )
        builder.add_edge("web_agent", "merge_results")
        
        # 4. Merge -> 評審委員會 (並行)
        builder.add_edge("merge_results", "eval_astraea")
        builder.add_edge("merge_results", "eval_solon")
        builder.add_edge("merge_results", "eval_muse")
        
        # 5. 評審委員會 -> 隊長 Gemini 裁決
        builder.add_edge("eval_astraea", "gemini_consolidate")
        builder.add_edge("eval_solon", "gemini_consolidate")
        builder.add_edge("eval_muse", "gemini_consolidate")
        
        # 6. 裁決 -> [條件路由] 及格走生成、不及格走拒絕
        builder.add_conditional_edges(
            "gemini_consolidate",
            self.route_after_consensus,
            ["generate", "refuse"]
        )
        
        # 7. Generate / Refuse -> 尾聲處理
        builder.add_edge("generate", "learn_and_format")
        builder.add_edge("refuse", "learn_and_format")
        builder.add_edge("learn_and_format", END)

        return builder.compile()

    # --- Gradio 呼叫入口 ---
    def handle_query(self, user_input, chat_history, force_web_search=False):
        """
        提供給前端 UI 呼叫的主要入口，負責觸發整個 LangGraph 的執行 (invoke)。
        """
        if chat_history is None: chat_history = []
        
        initial_state = {
            "user_input": user_input,
            "chat_history": chat_history,
            "force_web_search": force_web_search
        }
        
        # 執行 StateGraph
        final_state = self.graph.invoke(initial_state)
        return "", final_state["chat_history"]

# --- [STEP 5] 啟動 UI ---
if __name__ == "__main__":
    rag_system = LangGraphRAG()

    def refresh_db():
        df = rag_system.get_db_df()
        learned_count = len(df[df['source'] == 'Learned'])
        stats = f"📊 總計: {len(df)} 筆 | 原生: {len(df)-learned_count} | 🧠 學習得來: {learned_count} 筆"
        return stats, df

    with gr.Blocks(theme="soft") as demo:
        gr.Markdown("# 🌸 AI 輕小說進化管理系統 (Google Cloud API 極速版) - ⚡️ LangGraph 核心")

        with gr.Tab("💬 AI 推薦對話"):
            chatbot = gr.Chatbot(label="對話歷史", height=500)
            msg_input = gr.Textbox(label="輸入需求", placeholder="我想看關於法國宮廷的故事... / 推薦一些硬核軍事作品")
            with gr.Row():
                force_web = gr.Checkbox(label="🌐 強制聯網搜尋 (略過本地知識庫)", value=False)
            with gr.Row():
                btn_submit = gr.Button("傳送", variant="primary")
                btn_clear = gr.Button("清除歷史")

            msg_input.submit(rag_system.handle_query, [msg_input, chatbot, force_web], [msg_input, chatbot])
            btn_submit.click(rag_system.handle_query, [msg_input, chatbot, force_web], [msg_input, chatbot])
            btn_clear.click(lambda: [], None, chatbot)

        with gr.Tab("🗄️ 學習資料庫管理"):
            with gr.Row():
                btn_refresh = gr.Button("🔄 重新整理資料庫", variant="secondary")
                label_stats = gr.Markdown("載入中...")
            table_novels = gr.Dataframe(interactive=False, wrap=True)

            btn_refresh.click(refresh_db, outputs=[label_stats, table_novels])
            demo.load(refresh_db, outputs=[label_stats, table_novels])

    demo.launch(debug=True, server_name="0.0.0.0")
