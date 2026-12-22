"""
Project Shiori · 舊書名重複資料清理工具
=====================================
清理書名正規化修正前，學習回填寫入的「未正規化書名」(如 `《無職轉生》(文庫版)`)。

判定規則：source='Learned' 且 normalize_book_title(title) != title 的資料為「髒資料」，
依正規化後的書名分組處理：
  A. 已存在同名乾淨資料         → 刪除髒資料
  B. 不存在同名乾淨資料 (單筆)   → 改名為正規化書名
  C. 多筆髒資料對應同一書名      → 保留摘要最長者並改名，其餘刪除
另外清除 Chroma 中「SQLite 已不存在」的孤兒向量 ID。

安全設計：
  * 預設 dry-run，只列出計畫；加上 --apply 才會修改資料
  * --apply 前自動備份 SQLite 與 Chroma 至 data/backups/<timestamp>/
  * SQLite 變更在單一 transaction 內完成，任何錯誤整批 rollback
  * source='Original' 原生資料永不修改或刪除
  * 不呼叫任何外部 API：改名書籍的向量由主程式下次啟動時的增量同步自動補建
  * 可重複執行：乾淨的資料庫重跑時動作數為 0

用法 (請先停止主程式，避免 SQLite 鎖定與 Chroma 併發寫入)：
  python scripts/dedupe_titles.py            # dry-run
  python scripts/dedupe_titles.py --apply    # 實際執行

Exit code：0 成功 ｜ 1 錯誤 (未修改任何資料) ｜ 2 SQLite 已清理但 Chroma 清理失敗 (請重跑)
"""
import argparse
import json
import logging
import os
import shutil
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional

# 關閉 Chroma telemetry (須在 import chromadb 之前設定)
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
# chromadb 0.5.5 與新版 posthog 不相容，即使關閉 telemetry 仍會印出無害的錯誤訊息，於此靜音
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from text_utils import normalize_book_title  # noqa: E402

# 預設值與 main_graph.LangGraphRAG 一致
DEFAULT_DB = "data/db/light_novel_offline.db"
DEFAULT_CHROMA = "data/chroma/ln_bge_index"
DEFAULT_COLLECTION = "ln_precision_bge"
DEFAULT_BACKUP_DIR = "data/backups"

EXIT_OK, EXIT_ERROR, EXIT_PARTIAL = 0, 1, 2


class CleanupError(Exception):
    """可預期的錯誤 (檔案不存在、資料表缺失、資料庫鎖定等)，以清楚訊息結束且不修改資料。"""


@dataclass
class Plan:
    deletes: List[Dict[str, str]] = field(default_factory=list)   # {title, case, duplicate_of}
    renames: List[Dict[str, str]] = field(default_factory=list)   # {old, new, case}
    chroma_deletes: List[str] = field(default_factory=list)
    chroma_status: str = "not_checked"
    skipped_original: List[Dict[str, str]] = field(default_factory=list)  # 僅報告
    possible_semantic_dups: List[List[str]] = field(default_factory=list)  # 僅報告

    @property
    def sql_action_count(self) -> int:
        return len(self.deletes) + len(self.renames)

    @property
    def total_action_count(self) -> int:
        return self.sql_action_count + len(self.chroma_deletes)


def log(msg: str) -> None:
    print(f"[LOG] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# 讀取
# --------------------------------------------------------------------------------------
def connect_db(db_path: str, busy_timeout: float) -> sqlite3.Connection:
    if not os.path.isfile(db_path):
        raise CleanupError(f"找不到 SQLite 資料庫：{db_path}（請確認在專案根目錄執行，或以 --db 指定路徑）")
    conn = sqlite3.connect(db_path, timeout=busy_timeout)
    conn.isolation_level = None  # 手動控制 transaction
    try:
        conn.execute("SELECT 1 FROM novels LIMIT 1")
    except sqlite3.OperationalError as e:
        conn.close()
        if "no such table" in str(e):
            raise CleanupError(f"資料庫中沒有 novels 資料表：{db_path}") from e
        if "locked" in str(e):
            raise CleanupError(f"資料庫被鎖定（主程式是否仍在執行？請先停止）：{e}") from e
        raise CleanupError(f"無法讀取資料庫：{e}") from e
    return conn


def load_rows(conn: sqlite3.Connection) -> List[Dict[str, Optional[str]]]:
    cur = conn.execute("SELECT title, genre, summary, tags, source FROM novels")
    return [dict(zip(("title", "genre", "summary", "tags", "source"), r)) for r in cur.fetchall()]


def open_chroma_collection(chroma_path: str, collection_name: str):
    """回傳 (collection, status)。目錄或 collection 不存在時回傳 (None, 原因)，不建立任何檔案。"""
    if not os.path.isdir(chroma_path):
        return None, f"skipped: Chroma 目錄不存在 ({chroma_path})"
    import chromadb

    # 使用預設 Settings (telemetry 已由環境變數關閉)，與主程式 langchain Chroma 的 client 設定一致
    client = chromadb.PersistentClient(path=chroma_path)
    try:
        return client.get_collection(collection_name), "ok"
    except Exception as e:  # chromadb 不同版本拋出的例外型別不同
        return None, f"skipped: 找不到 collection '{collection_name}' ({str(e)[:80]})"


# --------------------------------------------------------------------------------------
# 規劃
# --------------------------------------------------------------------------------------
def build_plan(rows: List[Dict[str, Optional[str]]]) -> Plan:
    plan = Plan()
    all_titles = {r["title"] for r in rows}

    groups: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        key = normalize_book_title(r["title"] or "")
        if not key or key == r["title"]:
            continue
        if r["source"] != "Learned":
            plan.skipped_original.append({"title": r["title"], "normalized": key, "source": r["source"]})
            continue
        groups[key].append(r)

    for key in sorted(groups):
        dirty = groups[key]
        if key in all_titles:
            # Case A：已有乾淨的同名資料
            for r in dirty:
                plan.deletes.append({"title": r["title"], "case": "A", "duplicate_of": key})
        else:
            # Case B / C：保留摘要最長者 (同長度以書名排序確保結果固定) 並改名
            keeper = max(dirty, key=lambda r: (len(r["summary"] or ""), r["title"]))
            case = "B" if len(dirty) == 1 else "C"
            plan.renames.append({"old": keeper["title"], "new": key, "case": case})
            for r in dirty:
                if r is not keeper:
                    plan.deletes.append({"title": r["title"], "case": "C", "duplicate_of": key})

    # 僅報告：清理後仍可能存在的「縮寫 vs 全名」語意重複 (如 GATE / GATE 奇幻自衛隊)
    final_titles = final_title_set(all_titles, plan)
    clean = sorted(t for t in final_titles if len(t) >= 2)
    for short in clean:
        for long in clean:
            if short != long and short in long:
                plan.possible_semantic_dups.append([short, long])
    return plan


def final_title_set(all_titles, plan: Plan) -> set:
    titles = set(all_titles)
    titles -= {d["title"] for d in plan.deletes}
    for rn in plan.renames:
        titles.discard(rn["old"])
        titles.add(rn["new"])
    return titles


def plan_chroma(plan: Plan, collection, all_titles) -> None:
    """Chroma 需刪除的 ID = 清理後 SQLite 不存在的所有 ID (含被刪/被改名的舊 ID 與既有孤兒)。"""
    if collection is None:
        return
    chroma_ids = set(collection.get(include=[])["ids"])
    plan.chroma_deletes = sorted(chroma_ids - final_title_set(all_titles, plan))


# --------------------------------------------------------------------------------------
# 執行
# --------------------------------------------------------------------------------------
def backup(db_path: str, chroma_path: str, backup_root: str, conn: sqlite3.Connection) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(backup_root, stamp)
    n = 1
    while os.path.exists(dest):  # 同一秒內重跑 (如 Chroma 失敗後立即重試) 時避免覆蓋既有備份
        dest = os.path.join(backup_root, f"{stamp}_{n}")
        n += 1
    os.makedirs(dest)
    # 以 SQLite online backup API 取得一致性快照 (比直接複製檔案安全)
    with sqlite3.connect(os.path.join(dest, os.path.basename(db_path))) as bk:
        conn.backup(bk)
    log(f"已備份 SQLite → {dest}/{os.path.basename(db_path)}")
    if os.path.isdir(chroma_path):
        shutil.copytree(chroma_path, os.path.join(dest, os.path.basename(chroma_path)))
        log(f"已備份 Chroma → {dest}/{os.path.basename(chroma_path)}")
    return dest


def apply_sql(conn: sqlite3.Connection, plan: Plan) -> None:
    """單一 transaction 內執行所有 SQLite 變更；任何錯誤整批 rollback。"""
    try:
        conn.execute("BEGIN IMMEDIATE")  # 立即取得寫入鎖，鎖定時快速失敗
    except sqlite3.OperationalError as e:
        raise CleanupError(f"無法取得資料庫寫入鎖（主程式是否仍在執行？請先停止）：{e}") from e
    try:
        for d in plan.deletes:
            cur = conn.execute("DELETE FROM novels WHERE title = ? AND source = 'Learned'", (d["title"],))
            if cur.rowcount != 1:
                raise RuntimeError(f"刪除 '{d['title']}' 影響 {cur.rowcount} 筆，預期 1 筆")
            log(f"SQL DELETE [{d['case']}] '{d['title']}' (重複於 '{d['duplicate_of']}')")
        for rn in plan.renames:
            cur = conn.execute("UPDATE novels SET title = ? WHERE title = ? AND source = 'Learned'",
                               (rn["new"], rn["old"]))
            if cur.rowcount != 1:
                raise RuntimeError(f"改名 '{rn['old']}' 影響 {cur.rowcount} 筆，預期 1 筆")
            log(f"SQL RENAME [{rn['case']}] '{rn['old']}' → '{rn['new']}'")
        conn.execute("COMMIT")
        log(f"SQLite transaction 已 commit（刪除 {len(plan.deletes)} 筆、改名 {len(plan.renames)} 筆）")
    except Exception:
        conn.execute("ROLLBACK")
        log("SQLite 發生錯誤，已整批 ROLLBACK，資料庫未變更")
        raise


def apply_chroma(collection, plan: Plan) -> None:
    if collection is None or not plan.chroma_deletes:
        return
    collection.delete(ids=plan.chroma_deletes)
    for cid in plan.chroma_deletes:
        log(f"CHROMA DELETE id='{cid}'")


# --------------------------------------------------------------------------------------
# 報告
# --------------------------------------------------------------------------------------
def print_plan(plan: Plan) -> None:
    log("========== 清理計畫 ==========")
    for d in plan.deletes:
        log(f"  [DELETE][Case {d['case']}] '{d['title']}'  (重複於 '{d['duplicate_of']}')")
    for rn in plan.renames:
        log(f"  [RENAME][Case {rn['case']}] '{rn['old']}' → '{rn['new']}'")
    for cid in plan.chroma_deletes:
        log(f"  [CHROMA DELETE] id='{cid}'")
    log(f"  Chroma 狀態: {plan.chroma_status}")
    for s in plan.skipped_original:
        log(f"  [略過][{s['source']}] '{s['title']}' 未正規化 (→ '{s['normalized']}')，原生資料不自動修改")
    for a, b in plan.possible_semantic_dups:
        log(f"  [僅供參考] 可能的語意重複: '{a}' ⊂ '{b}'，未自動處理")
    log(f"合計：SQL 刪除 {len(plan.deletes)} ｜ SQL 改名 {len(plan.renames)} ｜ Chroma 刪除 {len(plan.chroma_deletes)}")


def write_report(dest: str, plan: Plan, args, result: str, error: Optional[str]) -> str:
    path = os.path.join(dest, "report.json")
    data = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "db": args.db, "chroma": args.chroma, "collection": args.collection,
        "result": result, "error": error,
        "plan": asdict(plan),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log(f"報告已輸出 → {path}")
    return path


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def run(args) -> int:
    mode = "APPLY" if args.apply else "DRY-RUN"
    log(f"模式: {mode} ｜ DB: {args.db} ｜ Chroma: {args.chroma} ({args.collection})")

    conn = connect_db(args.db, args.busy_timeout)
    try:
        rows = load_rows(conn)
        log(f"讀取 {len(rows)} 筆書目（Learned {sum(r['source'] == 'Learned' for r in rows)} 筆）")
        plan = build_plan(rows)
        all_titles = {r["title"] for r in rows}

        collection, plan.chroma_status = open_chroma_collection(args.chroma, args.collection)
        if collection is None:
            log(f"⚠️ 警告: {plan.chroma_status}，僅處理 SQLite")
        plan_chroma(plan, collection, all_titles)
        print_plan(plan)

        if plan.total_action_count == 0:
            log("✅ 資料庫已是乾淨狀態，無需清理")
            return EXIT_OK
        if not args.apply:
            log("這是 dry-run，未修改任何資料。確認計畫無誤後請加上 --apply 執行")
            return EXIT_OK

        dest = backup(args.db, args.chroma, args.backup_dir, conn)
        if plan.sql_action_count:
            try:
                apply_sql(conn, plan)
            except Exception as e:
                write_report(dest, plan, args, "sql_failed_rolled_back", str(e))
                raise
        try:
            apply_chroma(collection, plan)
        except Exception as e:
            log(f"❌ Chroma 清理失敗: {e}")
            log("SQLite 已完成清理；請排除問題後重新執行本腳本，剩餘的 Chroma 孤兒 ID 會被補清")
            write_report(dest, plan, args, "chroma_failed", str(e))
            return EXIT_PARTIAL

        write_report(dest, plan, args, "success", None)
        if plan.renames:
            log(f"改名的 {len(plan.renames)} 本書將於主程式下次啟動時自動補建向量索引")
        log(f"✅ 清理完成。如需還原，請停止主程式後以 {dest} 內的檔案覆蓋 data/db 與 data/chroma")
        return EXIT_OK
    finally:
        conn.close()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="清理書名正規化修正前寫入的重複 / 未正規化書目")
    ap.add_argument("--apply", action="store_true", help="實際執行 (預設為 dry-run)")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--chroma", default=DEFAULT_CHROMA)
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--backup-dir", default=DEFAULT_BACKUP_DIR)
    ap.add_argument("--busy-timeout", type=float, default=5.0, help="SQLite 鎖定等待秒數")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except CleanupError as e:
        log(f"❌ 錯誤: {e}")
        return EXIT_ERROR
    except Exception as e:
        log(f"❌ 未預期錯誤 ({type(e).__name__}): {e}")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
