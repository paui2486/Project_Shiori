"""
scripts/dedupe_titles.py 離線測試。

在暫存目錄建立模擬的 SQLite + Chroma（含 Case A/B/C 髒資料、Original、孤兒向量），
驗證 dry-run、實際清理、備份、冪等性、與主程式增量同步的銜接，以及各種錯誤處理。

執行：
  python -m pytest tests/test_dedupe_titles.py -v -s
"""
import json
import os
import sqlite3
import sys

import pytest

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import chromadb  # noqa: E402
import dedupe_titles as dd  # noqa: E402

COLLECTION = "ln_precision_bge"

# (title, genre, summary, tags, source)
SEED = [
    # 乾淨資料
    ("GATE 奇幻自衛隊", "異世界/軍事", "自衛隊穿越異世界之門。", "自衛隊", "Original"),
    ("小書痴的下剋上", "異世界", "愛書少女推動文明革命。", "職人魂", "Original"),
    ("藥師少女的獨語", "宮廷推理", "後宮藥學推理。", "推理", "Learned"),
    # Case A：已有乾淨同名資料
    ("《GATE 奇幻自衛隊》(文庫版)", "軍事", "重複的 GATE。", "自衛隊", "Learned"),
    ("【輕小說】《小書痴的下剋上》", "異世界", "重複的小書痴。", "職人魂", "Learned"),
    # Case B：無乾淨同名資料，單筆 → 改名
    ("《星海自衛艦隊》", "科幻/軍事", "自衛隊艦隊被傳送到宇宙異世界。", "宇宙, 艦隊", "Learned"),
    # Case C：多筆髒資料對應同一書名 → 保留摘要最長者改名，其餘刪除
    ("《夜市料理人》", "美食", "短摘要。", "美食", "Learned"),
    ("「夜市料理人」 第2卷", "美食", "這是比較長的摘要，描述在台灣夜市擺攤的料理少女。", "美食, 夜市", "Learned"),
    # Original 但未正規化 → 只報告不處理
    ("《魔法禁書目錄》", "學園/超能力", "原生資料。", "超能力", "Original"),
]
ORPHAN_CHROMA_ID = "早已被刪除的書"


def make_env(tmp_path, seed=SEED, with_chroma=True):
    db = tmp_path / "data" / "db" / "light_novel_offline.db"
    chroma = tmp_path / "data" / "chroma" / "ln_bge_index"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE novels (title TEXT PRIMARY KEY, genre TEXT, summary TEXT, tags TEXT, source TEXT)")
    conn.executemany("INSERT INTO novels VALUES (?,?,?,?,?)", seed)
    conn.commit()
    conn.close()
    if with_chroma:
        client = chromadb.PersistentClient(path=str(chroma))
        col = client.get_or_create_collection(COLLECTION)
        ids = [r[0] for r in seed] + [ORPHAN_CHROMA_ID]
        col.add(ids=ids, embeddings=[[float(i), 1.0, 0.5] for i in range(len(ids))],
                documents=[f"書名: {i}" for i in ids])
    return {"db": str(db), "chroma": str(chroma), "backup": str(tmp_path / "data" / "backups")}


def cli(env, *extra):
    argv = ["--db", env["db"], "--chroma", env["chroma"], "--backup-dir", env["backup"], *extra]
    code = dd.main(argv)
    print(f"[TEST] exit code = {code}")
    return code


def sql_rows(env):
    conn = sqlite3.connect(env["db"])
    rows = {r[0]: {"summary": r[1], "tags": r[2], "source": r[3]}
            for r in conn.execute("SELECT title, summary, tags, source FROM novels")}
    conn.close()
    return rows


def chroma_ids(env):
    return set(chromadb.PersistentClient(path=env["chroma"]).get_collection(COLLECTION).get(include=[])["ids"])


def snapshot(env):
    return sql_rows(env), chroma_ids(env) if os.path.isdir(env["chroma"]) else None


# ======================================================================================
# 功能測試 (Functional Testing)
# ======================================================================================
def test_build_plan_cases():
    rows = [dict(zip(("title", "genre", "summary", "tags", "source"), r)) for r in SEED]
    plan = dd.build_plan(rows)
    deletes = {d["title"]: d["case"] for d in plan.deletes}
    renames = {r["old"]: (r["new"], r["case"]) for r in plan.renames}
    print(f"\n[TEST] deletes={deletes}\n[TEST] renames={renames}")
    assert deletes == {
        "《GATE 奇幻自衛隊》(文庫版)": "A",
        "【輕小說】《小書痴的下剋上》": "A",
        "《夜市料理人》": "C",
    }
    assert renames == {
        "《星海自衛艦隊》": ("星海自衛艦隊", "B"),
        "「夜市料理人」 第2卷": ("夜市料理人", "C"),
    }
    assert [s["title"] for s in plan.skipped_original] == ["《魔法禁書目錄》"]


def test_dry_run_changes_nothing(tmp_path):
    env = make_env(tmp_path)
    before = snapshot(env)
    assert cli(env) == 0
    assert snapshot(env) == before
    assert not os.path.exists(env["backup"]), "dry-run 不應建立備份"


def test_apply_cleans_sql_and_chroma(tmp_path):
    env = make_env(tmp_path)
    assert cli(env, "--apply") == 0
    rows = sql_rows(env)
    print(f"[TEST] 清理後 SQLite: {sorted(rows)}")

    # Case A：髒資料刪除，乾淨資料保留
    assert "《GATE 奇幻自衛隊》(文庫版)" not in rows and "GATE 奇幻自衛隊" in rows
    assert "【輕小說】《小書痴的下剋上》" not in rows and "小書痴的下剋上" in rows
    # Case B：改名且其他欄位保留
    assert "《星海自衛艦隊》" not in rows
    assert rows["星海自衛艦隊"] == {"summary": "自衛隊艦隊被傳送到宇宙異世界。", "tags": "宇宙, 艦隊", "source": "Learned"}
    # Case C：保留摘要最長者
    assert "《夜市料理人》" not in rows and "「夜市料理人」 第2卷" not in rows
    assert "台灣夜市" in rows["夜市料理人"]["summary"]
    # Original 一律不動 (含未正規化者)
    assert rows["《魔法禁書目錄》"]["source"] == "Original"
    assert len(rows) == 6

    ids = chroma_ids(env)
    print(f"[TEST] 清理後 Chroma: {sorted(ids)}")
    assert ORPHAN_CHROMA_ID not in ids
    assert not any(t in ids for t in ["《GATE 奇幻自衛隊》(文庫版)", "《星海自衛艦隊》", "《夜市料理人》", "「夜市料理人」 第2卷"])
    assert ids <= set(rows), "Chroma 不應再有 SQLite 不存在的 ID"
    # 改名後的新書名尚未有向量 (由主程式啟動時補建)
    assert "星海自衛艦隊" not in ids and "夜市料理人" not in ids


def test_backup_and_report_created(tmp_path):
    env = make_env(tmp_path)
    assert cli(env, "--apply") == 0
    (stamp,) = os.listdir(env["backup"])
    dest = os.path.join(env["backup"], stamp)
    assert sorted(os.listdir(dest)) == ["light_novel_offline.db", "ln_bge_index", "report.json"]
    # 備份內容為清理前的狀態
    conn = sqlite3.connect(os.path.join(dest, "light_novel_offline.db"))
    assert conn.execute("SELECT COUNT(*) FROM novels").fetchone()[0] == len(SEED)
    conn.close()
    report = json.load(open(os.path.join(dest, "report.json"), encoding="utf-8"))
    assert report["result"] == "success"
    assert len(report["plan"]["deletes"]) == 3 and len(report["plan"]["renames"]) == 2


def test_idempotent_second_run(tmp_path, capsys):
    env = make_env(tmp_path)
    assert cli(env, "--apply") == 0
    after_first = snapshot(env)
    assert cli(env, "--apply") == 0
    out = capsys.readouterr().out
    assert "無需清理" in out
    assert snapshot(env) == after_first
    assert len(os.listdir(env["backup"])) == 1, "無動作時不應再建立備份"


def test_clean_database_reports_nothing(tmp_path, capsys):
    env = make_env(tmp_path, seed=SEED[:3])
    col = chromadb.PersistentClient(path=env["chroma"]).get_collection(COLLECTION)
    col.delete(ids=[ORPHAN_CHROMA_ID])
    assert cli(env, "--apply") == 0
    assert "無需清理" in capsys.readouterr().out


def test_semantic_dups_reported_not_touched(tmp_path, capsys):
    seed = SEED[:3] + [("GATE", "軍事", "縮寫條目。", "自衛隊", "Learned")]
    env = make_env(tmp_path, seed=seed, with_chroma=False)
    assert cli(env, "--apply") == 0
    out = capsys.readouterr().out
    assert "可能的語意重複: 'GATE' ⊂ 'GATE 奇幻自衛隊'" in out
    assert "GATE" in sql_rows(env)


def test_main_graph_reembeds_renamed_titles(tmp_path, monkeypatch):
    """清理後啟動主程式：增量同步應自動補建改名書籍的向量。"""
    os.environ.setdefault("GOOGLE_API_KEY", "fake-key-for-offline-test")
    from langchain_core.embeddings import DeterministicFakeEmbedding
    import main_graph as mg

    env = make_env(tmp_path)
    assert cli(env, "--apply") == 0
    monkeypatch.chdir(tmp_path)  # LangGraphRAG 使用相對路徑 data/...
    monkeypatch.setattr(mg, "embeddings", DeterministicFakeEmbedding(size=3))
    mg.LangGraphRAG()
    ids = chroma_ids(env)
    print(f"[TEST] 主程式啟動後 Chroma: {sorted(ids)}")
    assert {"星海自衛艦隊", "夜市料理人"} <= ids
    assert ids == set(sql_rows(env))


# ======================================================================================
# 錯誤處理測試 (Error Handling Testing)
# ======================================================================================
def test_missing_db_file(tmp_path, capsys):
    env = {"db": str(tmp_path / "nope.db"), "chroma": str(tmp_path / "c"), "backup": str(tmp_path / "b")}
    assert cli(env, "--apply") == dd.EXIT_ERROR
    out = capsys.readouterr().out
    assert "找不到 SQLite 資料庫" in out and "Traceback" not in out


def test_missing_novels_table(tmp_path, capsys):
    db = tmp_path / "empty.db"
    sqlite3.connect(db).close()
    env = {"db": str(db), "chroma": str(tmp_path / "c"), "backup": str(tmp_path / "b")}
    assert cli(env) == dd.EXIT_ERROR
    assert "沒有 novels 資料表" in capsys.readouterr().out


def test_missing_chroma_still_cleans_sql(tmp_path, capsys):
    env = make_env(tmp_path, with_chroma=False)
    assert cli(env, "--apply") == 0
    out = capsys.readouterr().out
    assert "Chroma 目錄不存在" in out
    assert "星海自衛艦隊" in sql_rows(env)
    assert not os.path.exists(env["chroma"]), "不應建立 Chroma 目錄"


def test_missing_chroma_collection(tmp_path, capsys):
    env = make_env(tmp_path)
    assert cli(env, "--collection", "no_such_collection") == 0
    assert "找不到 collection" in capsys.readouterr().out


def test_sql_failure_rolls_back(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    before = snapshot(env)

    real_apply = dd.apply_sql

    def failing_apply(conn, plan):
        # 執行完所有刪除後、在改名途中注入失敗
        plan.renames.append({"old": "不存在的書", "new": "X", "case": "B"})
        real_apply(conn, plan)

    monkeypatch.setattr(dd, "apply_sql", failing_apply)
    assert cli(env, "--apply") == dd.EXIT_ERROR
    assert snapshot(env) == before, "SQL 失敗時 SQLite 與 Chroma 都應維持原狀"
    (stamp,) = os.listdir(env["backup"])
    report = json.load(open(os.path.join(env["backup"], stamp, "report.json"), encoding="utf-8"))
    assert report["result"] == "sql_failed_rolled_back"


def test_chroma_failure_is_partial_and_rerun_recovers(tmp_path, monkeypatch, capsys):
    env = make_env(tmp_path)

    def boom(collection, plan):
        raise RuntimeError("模擬 Chroma 寫入失敗")

    monkeypatch.setattr(dd, "apply_chroma", boom)
    assert cli(env, "--apply") == dd.EXIT_PARTIAL
    assert "請排除問題後重新執行" in capsys.readouterr().out
    assert "星海自衛艦隊" in sql_rows(env), "SQLite 應已完成清理"
    assert ORPHAN_CHROMA_ID in chroma_ids(env), "Chroma 尚未清理"

    monkeypatch.undo()
    assert cli(env, "--apply") == 0, "重跑應補清 Chroma"
    assert chroma_ids(env) <= set(sql_rows(env))


def test_locked_database_fails_fast(tmp_path, capsys):
    env = make_env(tmp_path)
    locker = sqlite3.connect(env["db"])
    locker.isolation_level = None
    locker.execute("BEGIN EXCLUSIVE")  # 模擬主程式正持有寫入鎖
    try:
        assert cli(env, "--apply", "--busy-timeout", "0.5") == dd.EXIT_ERROR
        out = capsys.readouterr().out
        assert "主程式是否仍在執行" in out and "Traceback" not in out
    finally:
        locker.execute("ROLLBACK")
        locker.close()
    assert "《星海自衛艦隊》" in sql_rows(env), "鎖定時不應修改任何資料"


def test_backup_dir_collision_same_second(tmp_path, monkeypatch):
    """同一秒內連續執行時，備份目錄不可衝突或覆蓋。"""
    class FrozenDatetime(dd.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 22, 9, 0, 0)

    monkeypatch.setattr(dd, "datetime", FrozenDatetime)
    env = make_env(tmp_path)
    os.makedirs(os.path.join(env["backup"], "20261222_090000"))  # 模擬同一秒已存在的備份
    assert cli(env, "--apply") == 0
    assert sorted(os.listdir(env["backup"])) == ["20261222_090000", "20261222_090000_1"]
