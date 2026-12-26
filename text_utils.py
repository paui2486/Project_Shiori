"""
Project Shiori 純文字處理工具 (無外部 API 相依)。

獨立成模組，讓 main_graph.py、資料清理腳本 (scripts/dedupe_titles.py) 與測試
都能共用，而不必 import main_graph 連帶初始化 Gemini / Gradio / Embedding。
"""
import html
import re
import unicodedata


def _strip_html(text: str) -> str:
    """移除 Brave 回傳摘要中的 <strong> 等 HTML 標籤並還原 HTML entities"""
    return html.unescape(re.sub(r"<[^>]+>", "", text or ""))

def normalize_book_title(title: str) -> str:
    """
    [強固型書名正規化清洗器]
    規則：
    1. 剝除開頭常見的前綴標籤：如 【輕小說】、[小說]、(文庫) 等
    2. 剝除成對包裹之書名號或引號：《...》, 〈...〉, 「...」, 『...』, 【...】
    3. 清除結尾括號備註（含英文/中文括號、方括號、中括號）：如 (文庫版)、[完結]、（角川Sneaker文庫）、(日文原名/別名)
    4. 清除末尾集數/卷數/冊數：如 第01卷、第2集、Vol.1、全10冊
    5. 清除末尾版本後綴：如 特別版、完全版、文庫版、限定版、特裝版、愛藏版、新裝版、重置版、單行本
    6. 多餘空白收斂，嚴格保留詞間正常空格（絕不以空白切割書名，保護中英混雜標題如 'GATE 奇幻自衛隊'、'Sword Art Online'）
    """
    if not title:
        return ""

    t = title.strip()

    # 1. 剝除開頭的前綴標籤：如 【輕小說】、[小說]、(文庫)
    t = re.sub(r"^\s*[\(（【\[](?:輕小說|小說|文庫|連載|完結)[\)）】\]]\s*", "", t, flags=re.IGNORECASE)

    # 2. 剝除外層成對包裹之書名號或引號
    enclosing_pairs = [("《", "》"), ("〈", "〉"), ("「", "」"), ("『", "』"), ("【", "】"), ("（", "）"), ("(", ")"), ("[", "]")]

    def _unwrap(text: str) -> str:
        changed = True
        while changed:
            changed = False
            text = text.strip()
            for left, right in enclosing_pairs:
                if text.startswith(left) and text.endswith(right):
                    text = text[len(left):-len(right)].strip()
                    changed = True
                    break
        return text

    t = _unwrap(t)

    # 3. 清除結尾的括號備註（含英文/中文括號、方括號、中括號）
    t = re.sub(r"\s*[\(（【\[][^\(\)（）【】\[\]]+[\)）】\]]\s*$", "", t)

    # 4. 清除末尾的集數、卷數、冊數（如 第01卷、第2集、Vol.1、全10冊）
    t = re.sub(r"\s*(?:第\s*\d+\s*[卷冊集期部季]|Vol(?:\.|\s*)\d+|全\s*\d+\s*[卷冊集])\s*$", "", t, flags=re.IGNORECASE)

    # 5. 清除末尾未加括號的版本後綴（如 特別版、完全版、文庫版、限定版、特裝版、愛藏版、新裝版）
    t = re.sub(r"\s*(?:特別版|完全版|文庫版|限定版|特裝版|愛藏版|新裝版|重置版|單行本)\s*$", "", t)

    # 6. 若清除版本後綴後又露出了結尾括號備註，重複清理一次
    t = re.sub(r"\s*[\(（【\[][^\(\)（）【】\[\]]+[\)）】\]]\s*$", "", t)

    # 6.5 後綴清除後才露出的外層書名號 (如 '《無職轉生》(文庫版) 第1卷' → '《無職轉生》')，再剝除一次
    t = _unwrap(t)

    # 7. 多餘空格收斂（連續空格縮減為單一空格），但絕不依空白截斷中英文詞彙！
    t = re.sub(r"\s+", " ", t).strip()

    return t or title.strip()


def _fold(text: str) -> str:
    """統一全半形 (NFKC) 與大小寫。"""
    return unicodedata.normalize("NFKC", text or "").casefold()


def title_match_key(title: str) -> str:
    """書名比對用的鍵值：統一全半形與大小寫，並移除空白、標點與符號。"""
    return "".join(ch for ch in _fold(title) if ch.isalnum())


def title_in_text(title: str, text: str) -> bool:
    """
    判斷書名是否真的出現在來源文字中 (忽略全半形、大小寫、空白與標點差異)。
    純英數書名會檢查單字邊界，避免 'GATE' 誤中 'navigate'、'86' 誤中 '1986'。
    """
    key = title_match_key(title)
    if len(key) < 2:
        return False
    if key.isascii():
        words = re.findall(r"[0-9a-z]+", _fold(title))
        pattern = r"(?<![0-9a-z])" + r"[\W_]*".join(words) + r"(?![0-9a-z])"
        return re.search(pattern, _fold(text)) is not None
    return key in title_match_key(text)
