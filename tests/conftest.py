"""pytest 共用設定。"""
import os

import pytest

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


@pytest.fixture(autouse=True)
def _isolate_chromadb():
    """
    chromadb 在同一個 process 內會快取 client/system 狀態，不同測試的暫存目錄若使用同名 collection
    可能互相干擾 (例如維度不一致)。實際執行時腳本與主程式為獨立 process，不受影響；
    此處於每個測試前後清除快取，確保測試彼此隔離。
    """
    from chromadb.api.client import SharedSystemClient

    SharedSystemClient.clear_system_cache()
    yield
    SharedSystemClient.clear_system_cache()
