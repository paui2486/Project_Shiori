"""
CRAG (Corrective RAG) 離線測試。

以假物件 (Fake LLM / Fake Brave / Fake Embedding) 取代所有外部 API，
在實體 SQLite + Chroma (暫存目錄) 上驗證整張 LangGraph 狀態機的路由與錯誤處理。

執行：
  python -m pytest tests/test_crag.py -v -s
"""
import os
import sys
import json
import time
import sqlite3

import pytest

# 匯入 main_graph 前先設定假金鑰，避免初始化 Google 模型時因缺少金鑰而失敗 (不會發出任何網路請求)
os.environ.setdefault("GOOGLE_API_KEY", "fake-key-for-offline-test")
os.environ.setdefault("BRAVESEARCH_KEY", "fake-key-for-offline-test")
os.environ.setdefault("openroute_KEY", "fake-key-for-offline-test")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import main_graph as mg

LOCAL_BOOKS = [
    ("GATE 奇幻自衛隊", "異世界/軍事", "自衛隊穿越異世界之門與奇幻帝國交戰。", "自衛隊, 異世界, 軍事"),
    ("鬼滅之刃", "和風/戰鬥", "少年為拯救變成鬼的妹妹踏上斬鬼之路。", "鬼, 大正, 戰鬥"),
]

WEB_RESULT = "標題: 新作《星海自衛艦隊》\n摘要: 自衛隊艦隊被傳送至宇宙異世界的最新輕小說。\n連結: https://example.com/new"


# --------------------------------------------------------------------------------------
# Fake 外部服務
# --------------------------------------------------------------------------------------
class FakeWorld:
    """集中管理所有假外部服務的行為與呼叫紀錄。"""

    def __init__(self):
        self.brave_calls = 0
        self.grader_calls = 0
        self.brave_behavior = lambda q: WEB_RESULT
        # 預設評分器：依書名回傳指定分數
        self.grader_scores = {}
        self.grader_raw = None          # 若設定，直接回傳此字串 (測試異常輸出)
        self.grader_sleep = 0.0
        self.recommend_titles = ["GATE 奇幻自衛隊"]

    # --- Gemini 主模型 (plan / generate) ---
    def main_llm(self, prompt_val):
        text = prompt_val.to_string()
        if "檢索專家" in text:
            return AIMessage(content=json.dumps({
                "normalized_query": "自衛隊 異世界",
                "potential_titles": ["自衛隊"],
                "search_query_web": "自衛隊 異世界 輕小說",
            }, ensure_ascii=False))
        if "推薦員" in text:
            recs = [{"title": t, "genre": "異世界", "summary": f"{t} 的摘要", "tags": "測試",
                     "reason": "符合需求", "relevance_score": 90} for t in self.recommend_titles]
            return AIMessage(content=json.dumps(
                {"text_content": "為您推薦以下作品：", "recommendations": recs}, ensure_ascii=False))
        raise AssertionError(f"未預期的主模型 prompt: {text[:80]}")

    # --- Gemini 評審模型 (CRAG grader / Astraea / Solon) ---
    def evaluator_llm(self, prompt_val):
        text = prompt_val.to_string()
        if "檢索品質評分員" in text:
            self.grader_calls += 1
            if self.grader_sleep:
                time.sleep(self.grader_sleep)
            if self.grader_raw is not None:
                return AIMessage(content=self.grader_raw)
            grades = [{"title": t, "score": sc, "reason": "測試"} for t, sc in self.grader_scores.items()]
            return AIMessage(content=json.dumps({"grades": grades}, ensure_ascii=False))
        return AIMessage(content=json.dumps(self._judge(text), ensure_ascii=False))

    # --- OpenRouter (Muse) ---
    def openrouter_llm(self, prompt_val):
        return AIMessage(content=json.dumps(self._judge(prompt_val.to_string()), ensure_ascii=False))

    @staticmethod
    def _judge(text):
        """MoE 評審：檢索資料為空 → 低分；否則高分。"""
        content = text.split("檢索資料：", 1)[-1].split("The output should be", 1)[0]
        empty = not content.replace("[本地知識庫資料]", "").replace("[聯網搜尋資料]", "").strip()
        return {"score": 0.1 if empty else 0.9, "reason": "空資料" if empty else "資料充分"}

    # --- Brave Search ---
    def brave(self, query, *a, **kw):
        self.brave_calls += 1
        return self.brave_behavior(query)


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = FakeWorld()
    monkeypatch.chdir(tmp_path)  # data/ 建立於暫存目錄，不污染專案資料
    monkeypatch.setattr(mg, "embeddings", DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(mg, "llm", RunnableLambda(w.main_llm))
    monkeypatch.setattr(mg, "evaluator_llm", RunnableLambda(w.evaluator_llm))
    monkeypatch.setattr(mg, "openrouter_llm", RunnableLambda(w.openrouter_llm))
    monkeypatch.setattr(mg, "brave_search", w.brave)
    return w


@pytest.fixture
def rag(world):
    os.makedirs("data/db", exist_ok=True)
    conn = sqlite3.connect("data/db/light_novel_offline.db")
    conn.execute("CREATE TABLE IF NOT EXISTS novels (title TEXT PRIMARY KEY, genre TEXT, summary TEXT, tags TEXT, source TEXT)")
    conn.executemany("INSERT OR IGNORE INTO novels VALUES (?,?,?,?,'Original')", LOCAL_BOOKS)
    conn.commit()
    conn.close()
    r = mg.LangGraphRAG()
    # 向量檢索在假 Embedding 下結果隨機，改為空結果，讓本地命中完全由關鍵字檢索決定 (可預測)
    r.vector_db.similarity_search_with_relevance_scores = lambda *a, **kw: []
    return r


def run(rag, query="主角是自衛隊被捲入異世界", force_web=False):
    """執行整張狀態機並回傳最終狀態 (累積所有節點輸出) 與走訪節點順序。"""
    state_in = {"user_input": query, "chat_history": [], "force_web_search": force_web}
    final, visited = dict(state_in), []
    for update in rag.graph.stream(state_in, stream_mode="updates"):
        for node, out in update.items():
            visited.append(node)
            if isinstance(out, dict):
                final.update(out)
    print(f"\n[TEST] 走訪節點: {visited}")
    print(f"[TEST] grade={final.get('local_grade')} score={final.get('local_grade_score')} "
          f"source={final.get('source_tag')} web_used={final.get('web_used')}")
    return final, visited


def db_titles():
    conn = sqlite3.connect("data/db/light_novel_offline.db")
    rows = {r[0]: r[1] for r in conn.execute("SELECT title, source FROM novels")}
    conn.close()
    return rows


# ======================================================================================
# 功能測試 (Functional Testing)
# ======================================================================================
def test_graph_compiles_with_12_nodes(rag):
    nodes = set(rag.graph.get_graph().nodes) - {"__start__", "__end__"}
    print(f"\n[TEST] 節點: {sorted(nodes)}")
    assert len(nodes) == 12
    assert "grade_local" in nodes


def test_correct_skips_brave(rag, world):
    world.grader_scores = {"GATE 奇幻自衛隊": 0.95}
    final, visited = run(rag)
    assert final["local_grade"] == mg.GRADE_CORRECT
    assert "web_agent" not in visited
    assert world.brave_calls == 0
    assert final["source_tag"] == "【本地知識庫】"
    assert final["web_used"] is False
    assert "GATE 奇幻自衛隊" in final["context_str"]
    assert "generate" in visited


def test_ambiguous_merges_local_and_web(rag, world):
    world.grader_scores = {"GATE 奇幻自衛隊": 0.55}
    final, visited = run(rag)
    assert final["local_grade"] == mg.GRADE_AMBIGUOUS
    assert world.brave_calls == 1
    assert final["source_tag"] == "【混合模式】"
    assert final["web_used"] is True
    assert "[本地知識庫資料]" in final["context_str"] and "GATE 奇幻自衛隊" in final["context_str"]
    assert "[聯網搜尋資料]" in final["context_str"] and "星海自衛艦隊" in final["context_str"]


def test_incorrect_uses_web_only(rag, world):
    world.grader_scores = {"GATE 奇幻自衛隊": 0.1}
    final, visited = run(rag)
    assert final["local_grade"] == mg.GRADE_INCORRECT
    assert world.brave_calls == 1
    assert final["source_tag"].startswith("【聯網學習模式】")
    assert "GATE 奇幻自衛隊" not in final["context_str"]
    assert "星海自衛艦隊" in final["context_str"]


def test_no_local_results_goes_web(rag, world, monkeypatch):
    monkeypatch.setattr(rag, "_keyword_search", lambda *a, **kw: [])
    final, visited = run(rag, query="完全不存在的冷門關鍵字XYZ")
    assert world.grader_calls == 0, "本地無結果時不應呼叫評分器 LLM"
    assert final["local_grade"] == mg.GRADE_INCORRECT
    assert world.brave_calls == 1
    assert "grade_local" in visited and "web_agent" in visited


def test_force_web_bypasses_local_and_grader(rag, world):
    final, visited = run(rag, force_web=True)
    assert "local_agent" not in visited and "grade_local" not in visited
    assert world.grader_calls == 0
    assert world.brave_calls == 1
    assert final["source_tag"].startswith("【聯網學習模式】")


def test_knowledge_refinement_drops_low_score_docs(rag, world, monkeypatch):
    # 讓兩本書都命中本地，其中鬼滅之刃被評為不相關
    monkeypatch.setattr(rag, "_keyword_search", lambda *a, **kw: [
        mg.Document(page_content="", metadata={"title": "GATE 奇幻自衛隊"}),
        mg.Document(page_content="", metadata={"title": "鬼滅之刃"}),
    ])
    world.grader_scores = {"GATE 奇幻自衛隊": 0.9, "鬼滅之刃": 0.2}
    final, _ = run(rag)
    assert final["local_grade"] == mg.GRADE_CORRECT
    assert "GATE 奇幻自衛隊" in final["context_str"]
    assert "鬼滅之刃" not in final["context_str"]


def test_ambiguous_learns_new_book_but_not_local_variant(rag, world):
    world.grader_scores = {"GATE 奇幻自衛隊": 0.55}
    # 推薦清單同時包含本地作品 (寫法略異) 與 Web 新書
    world.recommend_titles = ["《GATE 奇幻自衛隊》(文庫版)", "星海自衛艦隊"]
    final, _ = run(rag)
    titles = db_titles()
    print(f"[TEST] 資料庫書目: {titles}")
    assert titles.get("星海自衛艦隊") == "Learned"
    assert len([t for t in titles if "GATE" in t]) == 1, "不應產生 GATE 重複變體條目"
    assert "已習得 1 本新書" in final["bot_msg"]


def test_correct_does_not_learn(rag, world):
    world.grader_scores = {"GATE 奇幻自衛隊": 0.95}
    world.recommend_titles = ["GATE 奇幻自衛隊", "某本LLM幻想出來的書"]
    run(rag)
    assert "某本LLM幻想出來的書" not in db_titles()


# ======================================================================================
# 錯誤處理測試 (Error Handling Testing)
# ======================================================================================
def test_grader_timeout_degrades_to_ambiguous(rag, world, monkeypatch):
    monkeypatch.setattr(mg, "CRAG_GRADER_TIMEOUT", 0.5)
    world.grader_sleep = 2.0
    world.grader_scores = {"GATE 奇幻自衛隊": 0.95}
    t0 = time.perf_counter()
    final, visited = run(rag)
    elapsed = time.perf_counter() - t0
    print(f"[TEST] 逾時情境總耗時: {elapsed:.2f}s")
    assert final["local_grade"] == mg.GRADE_AMBIGUOUS
    assert "評分器異常" in final["local_grade_reason"]
    assert world.brave_calls == 1
    assert "GATE 奇幻自衛隊" in final["context_str"], "降級時應保留全部本地資料"
    assert "learn_and_format" in visited


@pytest.mark.parametrize("raw", [
    "這不是 JSON !!!",
    json.dumps({"grades": []}),
    json.dumps({"grades": [{"foo": "bar"}]}),
    json.dumps({"something_else": 1}),
    json.dumps({"grades": [{"title": "GATE 奇幻自衛隊", "score": "非數字"}]}),
])
def test_grader_invalid_output_degrades_to_ambiguous(rag, world, raw):
    world.grader_raw = raw
    final, visited = run(rag)
    assert final["local_grade"] == mg.GRADE_AMBIGUOUS
    assert world.brave_calls == 1
    assert "learn_and_format" in visited


def test_grader_unknown_titles_ignored(rag, world):
    world.grader_scores = {"評分器幻想的書": 0.99, "GATE 奇幻自衛隊": 0.1}
    final, _ = run(rag)
    assert final["local_grade"] == mg.GRADE_INCORRECT, "未知書名的高分不可影響評級"


def test_grader_out_of_range_scores_clamped(rag, world):
    world.grader_scores = {"GATE 奇幻自衛隊": 1.5}
    final, _ = run(rag)
    assert final["local_grade_score"] == 1.0
    assert final["local_grade"] == mg.GRADE_CORRECT

    world.grader_scores = {"GATE 奇幻自衛隊": -0.2}
    final, _ = run(rag)
    assert final["local_grade_score"] == 0.0
    assert final["local_grade"] == mg.GRADE_INCORRECT


def test_brave_failure_on_incorrect_path_refuses_gracefully(rag, world):
    def boom(q):
        raise ConnectionError("Brave 503 Service Unavailable")
    world.brave_behavior = boom
    world.grader_scores = {"GATE 奇幻自衛隊": 0.1}
    final, visited = run(rag)
    assert final["local_grade"] == mg.GRADE_INCORRECT
    assert final["context_str"].strip() == "" or "評審委員會" not in final["context_str"]
    assert "refuse" in visited
    assert final["final_consensus_score"] < mg.CONSENSUS_THRESHOLD
    assert "learn_and_format" in visited


def test_brave_failure_on_ambiguous_path_still_uses_local(rag, world):
    def boom(q):
        raise TimeoutError("Brave timeout")
    world.brave_behavior = boom
    world.grader_scores = {"GATE 奇幻自衛隊": 0.55}
    final, visited = run(rag)
    assert final["local_grade"] == mg.GRADE_AMBIGUOUS
    assert "GATE 奇幻自衛隊" in final["context_str"]
    assert "generate" in visited


# ======================================================================================
# 書名正規化回歸測試 (CRAG 去重依賴此函式)
# ======================================================================================
@pytest.mark.parametrize("raw,expected", [
    ("《GATE 奇幻自衛隊》(文庫版)", "GATE 奇幻自衛隊"),
    ("《無職轉生》(文庫版) 第1卷", "無職轉生"),
    ("【輕小說】《小書痴》 完全版", "小書痴"),
    ("GATE 奇幻自衛隊", "GATE 奇幻自衛隊"),
    ("Sword Art Online Vol.1", "Sword Art Online"),
    ("Re:從零開始的異世界生活 第3卷", "Re:從零開始的異世界生活"),
    ("", ""),
])
def test_normalize_book_title(raw, expected):
    assert mg.normalize_book_title(raw) == expected
