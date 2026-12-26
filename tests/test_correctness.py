"""
推薦正確性離線測試：範圍攔截、學習失敗隔離、書名查核、評審 context 額度、系統異常訊息。

沿用 test_crag 的 Fake LLM / Brave / Embedding，不需要任何 API Key。
執行：python -m pytest tests/test_correctness.py -v -s
"""
import json
import time

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import main_graph as mg
from test_crag import db_titles, rag, run, world  # noqa: F401  (pytest fixtures)
from text_utils import title_in_text

LOCAL = "GATE 奇幻自衛隊"
WEB = "星海自衛艦隊"  # 出現在 test_crag.WEB_RESULT
FAKE = "模型自己編的書"


def patch_main_llm(monkeypatch, world, plan=None, answer=None):
    """覆寫 plan / generate 的 LLM 輸出 (dict 會與預設值合併，Exception 會被拋出)。"""
    def llm(prompt_val):
        is_plan = "檢索專家" in prompt_val.to_string()
        override = plan if is_plan else answer
        if isinstance(override, Exception):
            raise override
        base = json.loads(world.main_llm(prompt_val).content)
        return AIMessage(content=json.dumps({**base, **(override or {})}, ensure_ascii=False))
    monkeypatch.setattr(mg, "llm", RunnableLambda(llm))


def patch_judges(monkeypatch, world, scores, seen=None):
    """scores: {astraea/solon/muse: 分數或 Exception}；seen 用來收集各評審收到的 prompt。"""
    def judge(name, text):
        if seen is not None:
            seen[name] = text
        if isinstance(scores[name], Exception):
            raise scores[name]
        return AIMessage(content=json.dumps({"score": scores[name], "reason": "測試"}))

    def gemini(prompt_val):
        text = prompt_val.to_string()
        if "檢索品質評分員" in text:
            return world.evaluator_llm(prompt_val)
        return judge("astraea" if "Astraea" in text else "solon", text)

    monkeypatch.setattr(mg, "evaluator_llm", RunnableLambda(gemini))
    monkeypatch.setattr(mg, "openrouter_llm", RunnableLambda(lambda p: judge("muse", p.to_string())))


# ======================================================================================
# 功能測試 (Functional Testing)
# ======================================================================================
def test_out_of_scope_refused_before_any_retrieval(rag, world, monkeypatch):
    patch_main_llm(monkeypatch, world, plan={"is_in_scope": False})
    seen = {}
    patch_judges(monkeypatch, world, {"astraea": 1, "solon": 1, "muse": 1}, seen)
    final, visited = run(rag, query="幫我寫一段 Python 快速排序程式碼")
    assert visited == ["plan", "refuse", "learn_and_format"]
    assert world.brave_calls == 0 and world.grader_calls == 0 and seen == {}
    assert final["refuse_reason"] == mg.REFUSE_OUT_OF_SCOPE
    assert "不在範圍內" in final["bot_msg"]


def test_out_of_scope_through_ui_entry(rag, world, monkeypatch):
    patch_main_llm(monkeypatch, world, plan={"is_in_scope": False})
    _, history = rag.handle_query("今天天氣如何", None)
    assert len(history) == 1 and "不在範圍內" in history[0][1]


def test_force_web_bypasses_scope_gate(rag, world, monkeypatch):
    patch_main_llm(monkeypatch, world, plan={"is_in_scope": False})
    _, visited = run(rag, force_web=True)
    assert world.brave_calls == 1 and "eval_solon" in visited


def test_force_web_low_score_is_not_reported_as_out_of_scope(rag, world, monkeypatch):
    patch_main_llm(monkeypatch, world, plan={"is_in_scope": False})
    patch_judges(monkeypatch, world, {"astraea": 0, "solon": 0.1, "muse": 0.1})
    final, _ = run(rag, force_web=True)
    assert final["refuse_reason"] == mg.REFUSE_LOW_SCORE


def test_local_mode_removes_fabricated_title(rag, world, monkeypatch):
    world.grader_scores = {LOCAL: 0.95}
    world.recommend_titles = [LOCAL, FAKE]
    patch_main_llm(monkeypatch, world, answer={"text_content": f"推薦您{FAKE}！"})
    final, _ = run(rag)
    assert [b["title"] for b in final["recommendations"]] == [LOCAL]
    assert FAKE not in final["bot_msg"], "開場文字也不可再提到被移除的書"


def test_local_mode_all_fabricated_gives_no_recommendation(rag, world):
    world.grader_scores = {LOCAL: 0.95}
    world.recommend_titles = [FAKE]
    final, _ = run(rag)
    assert final["recommendations"] == [] and "找不到足夠相關" in final["bot_msg"]


def test_web_mode_marks_unverified_and_does_not_learn_it(rag, world):
    world.grader_scores = {LOCAL: 0.1}
    world.recommend_titles = [WEB, FAKE]
    final, _ = run(rag)
    lines = {t: next(ln for ln in final["bot_msg"].splitlines() if t in ln) for t in (WEB, FAKE)}
    assert "未能於來源中查核" in lines[FAKE] and "未能於來源中查核" not in lines[WEB]
    assert WEB in db_titles() and FAKE not in db_titles()


def test_judge_reason_is_not_evidence(rag, world, monkeypatch):
    """評審理由會附在 context_str 內，但不可當作書名存在的證據。"""
    monkeypatch.setattr(mg, "openrouter_llm", RunnableLambda(
        lambda p: AIMessage(content=json.dumps({"score": 0.9, "reason": f"很像{FAKE}"}, ensure_ascii=False))))
    world.grader_scores = {LOCAL: 0.95}
    world.recommend_titles = [FAKE]
    final, _ = run(rag)
    assert FAKE in final["context_str"]
    assert final["recommendations"] == []


def test_local_title_with_subtitle_uses_local_title(rag, world):
    world.grader_scores = {LOCAL: 0.95}
    world.recommend_titles = [f"{LOCAL}～在彼方戰鬥～", f"《{LOCAL}》"]
    final, _ = run(rag)
    assert [b["title"] for b in final["recommendations"]] == [LOCAL]


@pytest.mark.parametrize("title,text,expected", [
    ("ＧＡＴＥ　奇幻自衛隊", "書名: GATE 奇幻自衛隊", True),
    ("Re：從零開始的異世界生活", "《Re:從零開始的異世界生活》最新集", True),
    ("搖曳露營", "搖曳露營△", True),
    ("Sword Art Online", "the sword-art online series", True),
    ("GATE", "how to navigate the site", False),
    ("86", "出版於 1986 年", False),
    ("86", "《86－不存在的戰區－》", True),
    ("△", "搖曳露營△", False),
    ("不存在的書", "", False),
])
def test_title_in_text(title, text, expected):
    assert title_in_text(title, text) is expected


def test_mixed_mode_judges_see_web_data(rag, world, monkeypatch):
    monkeypatch.setattr(rag, "get_local_db_records_map", lambda titles: {LOCAL: "本" * 5000})
    world.grader_scores = {LOCAL: 0.55}
    world.brave_behavior = lambda q: "WEB_HEAD" + "網" * 5000
    seen = {}
    patch_judges(monkeypatch, world, {"astraea": 0.9, "solon": 0.9, "muse": 0.9}, seen)
    run(rag)
    assert set(seen) == {"astraea", "solon", "muse"}
    for name, text in seen.items():
        assert "WEB_HEAD" in text, f"{name} 看不到 Web 資料"
        assert text.count("本" * mg.JUDGE_LOCAL_LIMIT) == 1
        assert "網" * (mg.JUDGE_WEB_LIMIT - len("WEB_HEAD")) in text
        assert "網" * mg.JUDGE_WEB_LIMIT not in text


def test_judge_budget_unused_part_goes_to_other_side():
    state = {"source_tag": mg.TAG_MIXED, "local_context": "本" * 100, "web_context": "網" * 9000}
    assert mg.LangGraphRAG._judge_context(state).count("網") > 3800
    state = {"source_tag": mg.TAG_MIXED, "local_context": "本" * 9000, "web_context": "網" * 100}
    assert mg.LangGraphRAG._judge_context(state).count("本") > 3800


def test_benchmark_counts_early_refusal(rag, world, monkeypatch):
    import benchmark_rag as br
    monkeypatch.setattr(mg.requests, "post", mg.requests.post)  # 測試後還原 tracker 的包裝
    monkeypatch.setattr(mg, "brave_search", world.brave)
    patch_main_llm(monkeypatch, world, plan={"is_in_scope": False})
    item = {"cat": "refuse", "q": "今天天氣如何", "expect": "refuse", "titles": []}
    r = br.run_one(rag, br.OpenRouterUsageTracker(), item, br.BraveCallCounter())
    assert r["error"] is None and r["actual"] == "refuse" and r["passed"]
    assert r["refuse_reason"] == mg.REFUSE_OUT_OF_SCOPE and "不在範圍內" in r["bot_msg"]
    br.render_markdown([r], br.summarize([r]), "test")  # 沒有分數時報告仍可產生


# ======================================================================================
# 錯誤處理測試 (Error Handling Testing)
# ======================================================================================
@pytest.mark.parametrize("flag", [None, True, "true", "不確定", 0, []])
def test_ambiguous_scope_flag_is_let_through(rag, world, monkeypatch, flag):
    patch_main_llm(monkeypatch, world, plan={"is_in_scope": flag})
    world.grader_scores = {LOCAL: 0.95}
    _, visited = run(rag)
    assert "local_agent" in visited and "generate" in visited


def test_plan_failure_does_not_refuse(rag, world, monkeypatch):
    patch_main_llm(monkeypatch, world, plan=TimeoutError("plan timeout"))
    world.grader_scores = {LOCAL: 0.95}
    _, visited = run(rag, query="我想看 GATE 奇幻自衛隊")
    assert "local_agent" in visited and "generate" in visited


@pytest.mark.parametrize("mode", ["error", "timeout"])
def test_embedding_failure_keeps_reply_and_restart_backfills(rag, world, monkeypatch, mode):
    world.grader_scores = {LOCAL: 0.1}
    world.recommend_titles = [WEB]
    monkeypatch.setattr(mg, "LEARN_EMBED_TIMEOUT", 0.2)

    def add_documents(*a, **kw):
        if mode == "error":
            raise ConnectionError("embedding API 503")
        time.sleep(1)
    monkeypatch.setattr(rag.vector_db, "add_documents", add_documents)

    final, _ = run(rag)
    assert WEB in final["bot_msg"] and "已習得 1 本新書" in final["bot_msg"]
    assert db_titles().get(WEB) == "Learned"
    assert WEB not in rag.vector_db.get()["ids"]
    assert WEB in mg.LangGraphRAG().vector_db.get()["ids"], "重新啟動後應補上向量"


def test_sqlite_failure_keeps_reply(rag, world, monkeypatch):
    world.grader_scores = {LOCAL: 0.1}
    world.recommend_titles = [WEB]

    def boom(books):
        raise mg.sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(rag, "_learn_and_store", boom)
    final, _ = run(rag)
    assert WEB in final["bot_msg"] and "已習得" not in final["bot_msg"]


def test_incomplete_books_do_not_crash(rag, world, monkeypatch):
    world.grader_scores = {LOCAL: 0.1}
    patch_main_llm(monkeypatch, world, answer={"recommendations": [
        {"title": WEB}, {"genre": "沒有書名"}, "不是物件", None,
        {"title": FAKE, "relevance_score": "85%", "tags": ["a", "b"]},
    ]})
    final, _ = run(rag)
    assert [b["title"] for b in final["recommendations"]] == [WEB, FAKE]
    assert "(85%)" in final["bot_msg"] and "None" not in final["bot_msg"]
    assert WEB not in db_titles(), "缺少摘要與相關度的書不應寫入知識庫"


def test_generate_error_is_not_shown_to_user(rag, world, monkeypatch):
    world.grader_scores = {LOCAL: 0.95}
    patch_main_llm(monkeypatch, world, answer=RuntimeError("secret-internal-detail"))
    final, _ = run(rag)
    assert "請稍後再試" in final["bot_msg"] and "secret" not in final["bot_msg"]


ERR = TimeoutError("judge down")


@pytest.mark.parametrize("scores,reason", [
    ({"astraea": ERR, "solon": ERR, "muse": ERR}, mg.REFUSE_SYSTEM_ERROR),
    ({"astraea": 0.1, "solon": ERR, "muse": ERR}, mg.REFUSE_SYSTEM_ERROR),
    ({"astraea": 0.8, "solon": ERR, "muse": 0.1}, mg.REFUSE_SYSTEM_ERROR),   # 滿分時 0.67，會及格
    ({"astraea": ERR, "solon": 0.1, "muse": 0.1}, mg.REFUSE_LOW_SCORE),      # 滿分時 0.37，仍不及格
    ({"astraea": 0.1, "solon": 0.1, "muse": 0.1}, mg.REFUSE_LOW_SCORE),
])
def test_refusal_reason_distinguishes_judge_failure(rag, world, monkeypatch, scores, reason):
    world.grader_scores = {LOCAL: 0.95}
    patch_judges(monkeypatch, world, scores)
    final, visited = run(rag)
    assert "refuse" in visited and final["refuse_reason"] == reason
    assert ("暫時異常" in final["bot_msg"]) == (reason == mg.REFUSE_SYSTEM_ERROR)


@pytest.mark.parametrize("bad", ["high", None, float("nan")])
def test_invalid_judge_score_counts_as_failure(rag, world, monkeypatch, bad):
    world.grader_scores = {LOCAL: 0.95}
    patch_judges(monkeypatch, world, {"astraea": 0.9, "solon": 0.9, "muse": bad})
    final, visited = run(rag)
    assert final["eval_muse_failed"] and final["eval_muse_score"] == 0.5
    assert "generate" in visited


def test_brave_failure_vs_no_result(rag, world, monkeypatch):
    world.grader_scores = {LOCAL: 0.1}

    def boom(q):
        raise ConnectionError("Brave 503")
    world.brave_behavior = boom
    assert run(rag)[0]["refuse_reason"] == mg.REFUSE_SYSTEM_ERROR
    world.brave_behavior = lambda q: ""
    assert run(rag)[0]["refuse_reason"] == mg.REFUSE_LOW_SCORE
