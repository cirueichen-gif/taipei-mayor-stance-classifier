#!/usr/bin/env python3
"""政黑立場小站：本地 BERT 立場分類器 + 遮詞解釋。

只綁 127.0.0.1，不連外網、不儲存輸入文字、不記錄輸入內容。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
INDEX_FILE = BASE_DIR / "index.html"
ICON_FILE = BASE_DIR / "stance-demo.ico"
KB_FILE = Path(os.environ.get("STANCE_KB_FILE", str(BASE_DIR / "entities.json")))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from kb_retriever import load_database, retrieve_with_hits  # noqa: E402

APP_ID = "stance-demo"
MAX_TEXT_CHARS = 600
MAX_MODEL_TOKENS = 128
MAX_BODY_BYTES = 32_768
BATCH_SIZE = 16
OLLAMA_BASE_URL = os.environ.get("STANCE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("STANCE_OLLAMA_MODEL", "qwen35-9b-stance:latest")
OLLAMA_KEEP_ALIVE = "30m"

LABELS = {
    0: ("藍", "blue", "藍方（蔣萬安／國民黨）"),
    1: ("綠", "green", "綠方（沈伯洋／民進黨）"),
}

POLITICAL_CUE = re.compile(
    r"沈伯洋|蔣萬安|民進黨|國民黨|民進|國民|綠營|藍營|綠方|藍方|青鳥|塔綠班|"
    r"藍白|KMT|DPP|市長|議員|立委|選舉|投票|政見|政黑|市政|大巨蛋|漏水|"
    r"抗中保台|兩岸|台北|臺灣|台灣|政治",
    re.IGNORECASE,
)

CLOUD_SYSTEM_PROMPT = (
    "你是熟悉台灣 PTT 政黑板（HatePolitics）文化的立場分析員。主題：2026 台北市長選舉。"
    "A＝綠方（沈伯洋／民進黨；其支持者常被稱青鳥、塔綠班、DPP）。"
    "B＝藍方（蔣萬安／國民黨；其支持者常被稱藍白、KMT、國民黨）。"
    "請判斷發文者「真正」支持或偏向哪一方。鄉民常用反諷、反串、假裝稱讚、陰陽怪氣、"
    "引用對方說法再酸：字面誇某方，實際常是在酸他；罵某一方、說不支持某一方，就是偏向另一方"
    "（罵蔣萬安／不支持蔣萬安→A；罵沈伯洋／不支持沈伯洋→B）。"
    "範例：「沈伯洋真的超強，空降台北沒幾個月就把市政名詞背起來了呢」→B（酸沈）。"
    "「蔣市長好棒棒，大巨蛋漏水都能說成特色」→A（酸蔣）。"
    "「沈伯洋爛死了」→B（罵沈，支持藍）。「蔣萬安爛死了」→A（罵蔣，支持綠）。"
    "「支持沈伯洋！反正內湖塞車也不是他造成的，選上再說嘛」→B（反串成綠營支持者在酸）。"
    "請用繁體中文（台灣用法）判斷，不要被字面稱讚騙了。"
    "【判斷紀律】"
    "1. 嚴格區分「客觀事實」與「主觀立場」。單純陳述行程、記者會、新聞動態且無情緒修飾詞的句子，一律視為中立（請給出 綠方 50% / 藍方 50%）。"
    "2. 禁止過度腦補：不要因為提到某位政治人物就推測「發文者關注他所以支持他」，也不要預設所有中性句子都是在「準備開酸」。"
    "3. 只有在句子明確包含批評、讚美、情緒字眼，或「正面語氣搭配明顯負面事件（如漏水、出包）」時，才判定為反諷或立場偏向。"
    "4. 理由請一律使用台灣繁體中文，簡潔說明依據。"
    "若判定中立，ans 填「中立」、conf 填 0.5（綠方 50%／藍方 50%）；否則 ans 填 A（綠）或 B（藍）。"
    "reason 最後一句要明確以「因此偏向綠方」「因此偏向藍方」或「因此中立」作結，而且必須和 ans 一致。"
    "只輸出 JSON：{\"ans\":\"A\"或\"B\"或\"中立\",\"conf\":0到1的信心,"
    "\"reason\":\"用一到兩句繁體中文說明判斷理由，點出關鍵語氣或詞語\"}"
)

LOCAL_LLM_SYSTEM_PROMPT = (
    "你是台灣政治語意分析模型（2026 台北市長選舉：綠方＝沈伯洋／民進黨；藍方＝蔣萬安／國民黨）。\n"
    "請依序完成以下判斷，並只輸出單一合法 JSON（一律使用台灣繁體中文）：\n"
    "1. 若輸入附有【參考背景知識】，必須優先以背景知識中的人物陣營、別名與事件定義為準。\n"
    "2. 嚴格區分「客觀事實」與「主觀立場」：單純陳述行程、記者會、新聞動態且無情緒修飾詞時，is_factual_only 填 true，green_score 與 blue_score 一律填 50。\n"
    "3. 禁止過度腦補：不可因為提到某人就推測支持他，也不可預設中性新聞是在準備開酸。\n"
    "4. 偵測直白挺罵與反諷反串：罵某方或反諷某方即偏向另一方（罵蔣萬安→綠；罵沈伯洋→藍）。\n"
    "5. reason 限 1～2 句台灣繁體中文，最後一句必須明確以「因此偏向綠方」「因此偏向藍方」或「因此中立」作結，且與分數一致。\n"
    "6. 若句子僅稱讚或討論第三勢力（如柯文哲／民眾黨），或明確表示對藍綠兩方都失望、都不投，一律視為中立（50 / 50），不可強行歸類為藍方或綠方。\n\n"
    "輸出格式：\n"
    "{\"is_factual_only\": false, \"target\": \"對象\", \"tone\": \"語氣類型\", \"reason\": \"理由...\", \"green_score\": 0到100整數, \"blue_score\": 0到100整數}"
)


def _coerce_confidence(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("conf 不能是布林值。")
    if isinstance(value, (int, float)):
        confidence = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        if raw.endswith("%"):
            confidence = float(raw[:-1]) / 100.0
        else:
            confidence = float(raw)
    else:
        raise ValueError("conf 格式不對。")
    if 1.0 < confidence <= 100.0:
        confidence /= 100.0
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("conf 超出範圍。")
    return confidence


def _reason_direction(reason: str) -> str | None:
    """抓理由最後明確表態的方向：綠、藍、中立，或 None（無法判斷）。"""
    if not isinstance(reason, str) or not reason.strip():
        return None
    patterns = (
        r"(?:偏向|傾向於?|支持|挺|站在)\s*[「『]?(?P<dir>綠|藍)(?:方|營)?",
        r"(?:答案|ans|結論)[^。；]{0,6}(?:為|是)\s*[「『]?(?P<dir>綠|藍|中立)(?:方|營)?",
        r"(?:偏向|判定|結論|結果|因此|所以)[^。；]{0,4}(?P<dir>中立)",
    )
    matches: list[tuple[int, str]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, reason, re.IGNORECASE):
            prefix = reason[max(0, match.start() - 5) : match.start()]
            if re.search(r"不|未|沒有|無|非", prefix):
                continue
            matches.append((match.start(), match.group("dir")))
    if not matches:
        return None
    return max(matches, key=lambda item: item[0])[1]


def _reason_contradicts_answer(winner: int | None, reason: str) -> bool:
    direction = _reason_direction(reason)
    if direction is None:
        return False
    if winner is None:
        return direction != "中立"
    if direction == "中立":
        return True
    return direction != ("綠" if winner == 1 else "藍")


def _message_content(api_response: dict) -> str:
    try:
        content = api_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("API 回覆沒有 choices 或 message。") from exc
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("API 回覆內容是空的。")
    return content.strip()


def _parse_classifier_reply(content: str) -> tuple[int | None, float, str]:
    """解析 API 回覆的 JSON；兼容 markdown code fence 或前後多餘文字。"""
    raw = content.strip()
    candidates = [raw]
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    parsed: dict | None = None
    for candidate in candidates:
        try:
            loaded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            parsed = loaded
            break

    if parsed is not None:
        ans = str(parsed.get("ans", "")).strip().upper()
        conf_raw = parsed.get("conf", parsed.get("confidence", None))
        reason_raw = parsed.get("reason", parsed.get("explanation", ""))
        reason = reason_raw.strip() if isinstance(reason_raw, str) else ""
        if conf_raw is None:
            raise ValueError("API 回覆缺少 conf。")
        confidence = _coerce_confidence(conf_raw)
    else:
        match = re.search(r'"ans"\s*:\s*"?(A|B|中立|綠|藍|NEUTRAL|N)"?', raw, re.IGNORECASE)
        conf_match = re.search(r'"conf"\s*:\s*"?([0-9]*\.?[0-9]+%?)', raw)
        reason_match = re.search(r'"reason"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.S)
        if not match or not conf_match:
            raise ValueError("API 回覆不是可解析的 JSON。")
        ans = match.group(1).upper()
        confidence = _coerce_confidence(conf_match.group(1))
        reason = ""
        if reason_match:
            try:
                reason = json.loads('"' + reason_match.group(1) + '"').strip()
            except json.JSONDecodeError:
                reason = reason_match.group(1).strip()

    if ans in ("中立", "NEUTRAL", "N", "平手", "無法判定", "不確定", "中立（兩邊各 50%）"):
        winner = None
        confidence = 0.5
    elif ans in ("A", "1", "綠", "GREEN"):
        winner = 1
    elif ans in ("B", "0", "藍", "BLUE"):
        winner = 0
    else:
        raise ValueError("API 回覆的 ans 不是 A、B 或中立。")
    return winner, confidence, reason[:800]


def _extract_json_dict(content: str) -> dict | None:
    raw = content.strip()
    candidates = [raw]
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            loaded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded
    return None


def _parse_local_llm_payload(
    content: str,
) -> tuple[int | None, float, str, dict[str, float], float] | None:
    """解析新式結構化 JSON 並轉成前端既有格式；不是新格式就回傳 None。"""
    parsed = _extract_json_dict(content)
    if not parsed or "green_score" not in parsed or "blue_score" not in parsed:
        return None
    try:
        green = float(parsed["green_score"])
        blue = float(parsed["blue_score"])
    except (TypeError, ValueError):
        return None
    if not (green == green and blue == blue):  # 排除 NaN
        return None
    green, blue = max(0.0, green), max(0.0, blue)
    total = green + blue
    if total <= 0:
        green = blue = 50.0
    else:
        green, blue = green * 100.0 / total, blue * 100.0 / total

    reason_raw = parsed.get("reason", "")
    reason = reason_raw.strip()[:800] if isinstance(reason_raw, str) else ""
    factual_raw = parsed.get("is_factual_only", False)
    is_factual_only = factual_raw is True or (
        isinstance(factual_raw, str) and factual_raw.strip().lower() in {"true", "1", "yes"}
    ) or factual_raw == 1

    if is_factual_only or abs(green - blue) < 10:
        return None, 0.5, reason, {"green": 0.5, "blue": 0.5}, 0.0
    if green > blue:
        confidence = round(green / 100.0, 4)
        probs = {"green": round(green / 100.0, 4), "blue": round(blue / 100.0, 4)}
        return 1, confidence, reason, probs, round((green - blue) / 100.0, 4)
    confidence = round(blue / 100.0, 4)
    probs = {"green": round(green / 100.0, 4), "blue": round(blue / 100.0, 4)}
    return 0, confidence, reason, probs, round((blue - green) / 100.0, 4)


def _api_error_detail(exc: urllib.error.HTTPError, api_key: str) -> str:
    try:
        raw = exc.read(12_000).decode("utf-8", errors="replace")
    except Exception:
        return ""
    detail = raw.strip()
    try:
        parsed = json.loads(raw)
        error_obj = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(error_obj, dict):
            detail = str(error_obj.get("message", ""))
        elif isinstance(error_obj, str):
            detail = error_obj
        elif isinstance(parsed, dict):
            detail = str(parsed.get("message", parsed.get("detail", "")))
    except json.JSONDecodeError:
        pass
    if api_key:
        detail = detail.replace(api_key, "[已隱藏]")
    return " ".join(detail.split())[:260]


def call_cloud_classifier(
    text: str, base_url: str, model: str, api_key: str, thinking: bool
) -> tuple[int, dict]:
    """透過本機代理呼叫 OpenAI 相容 API；金鑰只在本次請求記憶體中使用。"""
    base = base_url.strip()
    parsed = urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return 400, {
            "ok": False,
            "error": "API Base URL 要是完整的 http 或 https 網址。",
        }
    endpoint = base.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"

    is_deepseek = (parsed.hostname or "").lower() == "api.deepseek.com"
    context_block = ""
    kb_hits: list[dict] = []
    try:
        context_block, kb_hits = retrieve_with_hits(text, KB_FILE)
    except Exception as exc:
        log(f"背景知識檢索失敗：{type(exc).__name__}")
    user_content = (
        f"{context_block}\n\n內容：\n{text}" if context_block else "內容：\n" + text
    )
    request_body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": CLOUD_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
    }
    if is_deepseek:
        request_body["temperature"] = 0
        request_body["max_tokens"] = 1500 if thinking else 350
        if not thinking:
            request_body["thinking"] = {"type": "disabled"}

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "FishHome-Stance-Demo/1.0",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            raw_response = response.read()
    except urllib.error.HTTPError as exc:
        detail = _api_error_detail(exc, api_key)
        log(f"API 呼叫失敗：HTTP {exc.code}")
        if exc.code in (401, 403):
            message = f"API 拒絕了這把金鑰（HTTP {exc.code}）。請確認金鑰與權限。"
        elif exc.code == 404:
            message = "API 找不到這個模型或路徑（HTTP 404）。請檢查模型名稱與 Base URL。"
        elif exc.code == 429:
            message = "API 說目前額度或速率到上限了（HTTP 429），稍後再試。"
        else:
            message = f"API 回應錯誤（HTTP {exc.code}）。"
            if detail:
                message += " " + detail
        return 502, {"ok": False, "error": message}
    except (TimeoutError, urllib.error.URLError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            log("API 呼叫逾時。")
            return 504, {
                "ok": False,
                "error": "等 API 回覆等到逾時（90 秒）。請再試一次，或把思考模式關掉。",
            }
        log(f"API 連線失敗：{type(reason).__name__}")
        return 502, {
            "ok": False,
            "error": "連不到這個 API。請檢查網路與 Base URL。",
        }
    except Exception as exc:
        log(f"API 呼叫發生未預期錯誤：{type(exc).__name__}")
        return 502, {"ok": False, "error": "呼叫 API 時發生錯誤，請再試一次。"}

    try:
        payload = json.loads(raw_response.decode("utf-8", errors="replace"))
        content = _message_content(payload)
        winner, confidence, reason = _parse_classifier_reply(content)
    except (ValueError, json.JSONDecodeError) as exc:
        log(f"API 回覆無法解析：{type(exc).__name__}")
        return 502, {
            "ok": False,
            "error": "API 有回應，但回覆格式看不懂；請再試一次或換個模型。",
        }
    if _reason_contradicts_answer(winner, reason):
        log("API 回覆的答案與理由矛盾，已丟棄。")
        return 502, {
            "ok": False,
            "error": "模型這次給的答案和理由對不上，已不採用；請再按一次。",
        }

    return 200, _llm_result_payload(
        text,
        winner,
        confidence,
        reason,
        mode="api",
        model=model,
        thinking=bool(is_deepseek and thinking),
        kb_hits=kb_hits,
    )


def _llm_result_payload(
    text: str,
    winner: int | None,
    confidence: float,
    reason: str,
    *,
    mode: str,
    model: str,
    thinking: bool,
    probs_override: dict[str, float] | None = None,
    margin_override: float | None = None,
    kb_hits: list[dict] | None = None,
) -> dict:
    if winner is None:
        label = "中立"
        label_key = "neutral"
        label_full = "中立（綠方 50%／藍方 50%）"
        other_label = "中立"
        other_key = "neutral"
        other_full = "中立（綠方 50%／藍方 50%）"
        confidence = 0.5
        probs = {"green": 0.5, "blue": 0.5}
        margin = 0.0
    else:
        label, label_key, label_full = LABELS[winner]
        other_label, other_key, other_full = LABELS[1 - winner]
        if probs_override is not None:
            probs = probs_override
            margin = margin_override if margin_override is not None else round(abs(confidence - (1.0 - confidence)), 4)
        else:
            probs = {
                label_key: round(confidence, 4),
                other_key: round(1.0 - confidence, 4),
            }
            margin = round(abs(confidence - (1.0 - confidence)), 4)
    return {
        "ok": True,
        "mode": mode,
        "text": text,
        "label": label,
        "label_key": label_key,
        "label_full": label_full,
        "other_label": other_label,
        "other_label_key": other_key,
        "other_label_full": other_full,
        "confidence": round(confidence, 4),
        "margin": margin,
        "probs": probs,
        "reason": reason
        or "這次模型沒有附解釋；可以再按一次，讓它補上理由。",
        "api_model": model,
        "thinking": thinking,
        "kb_hits": kb_hits or [],
    }


def call_local_llm(text: str) -> tuple[int, dict]:
    """呼叫 K 槽 Ollama 裡的 Qwen3.5 9B；完全在本機、免金鑰。"""
    kb_hits: list[dict] = []
    try:
        context_block, kb_hits = retrieve_with_hits(text, KB_FILE)
    except Exception as exc:
        log(f"背景知識檢索失敗：{type(exc).__name__}")
        context_block = ""
    user_content = (
        f"{context_block}\n\n【待判斷句子】\n{text}" if context_block else text
    )
    body = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": LOCAL_LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 320},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    request = urllib.request.Request(
        OLLAMA_BASE_URL + "/api/chat",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "FishHome-Stance-Demo/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        log(f"本機 9B 呼叫失敗：HTTP {exc.code}")
        if exc.code == 404:
            return 404, {
                "ok": False,
                "error": f"找不到本機 9B 模型（{OLLAMA_MODEL}）。請確認 K 槽的 Ollama 模型還在。",
            }
        return 502, {
            "ok": False,
            "error": f"本機 9B 模型回應錯誤（HTTP {exc.code}）；請稍後再試。",
        }
    except (TimeoutError, urllib.error.URLError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            log("本機 9B 呼叫逾時。")
            return 504, {
                "ok": False,
                "error": "本機 9B 等太久（300 秒）。第一次暖機比較慢，請稍等再按一次。",
            }
        log(f"本機 9B 連線失敗：{type(reason).__name__}")
        return 503, {
            "ok": False,
            "error": "本機 9B 服務還沒準備好。請稍等幾秒再試；若一直沒有，雙擊桌面捷徑會重新帶起它。",
        }
    except Exception as exc:
        log(f"本機 9B 發生未預期錯誤：{type(exc).__name__}")
        return 502, {"ok": False, "error": "呼叫本機 9B 時發生錯誤，請再試一次。"}

    try:
        payload = json.loads(raw.decode("utf-8", errors="replace"))
        content = payload["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("content 不是字串。")
        structured = _parse_local_llm_payload(content)
        if structured is not None:
            winner, confidence, reason, probs_override, margin_override = structured
        else:
            winner, confidence, reason = _parse_classifier_reply(content)
            probs_override, margin_override = None, None
    except Exception as exc:
        log(f"本機 9B 回覆無法解析：{type(exc).__name__}")
        return 502, {
            "ok": False,
            "error": "本機 9B 有回應，但格式看不懂；請再試一次。",
        }
    if _reason_contradicts_answer(winner, reason):
        log("本機 9B 回覆的答案與理由矛盾，已丟棄。")
        return 502, {
            "ok": False,
            "error": "本機 9B 這次給的答案和理由對不上，已不採用。",
        }
    return 200, _llm_result_payload(
        text,
        winner,
        confidence,
        reason,
        mode="local_llm",
        model=OLLAMA_MODEL,
        thinking=False,
        probs_override=probs_override,
        margin_override=margin_override,
        kb_hits=kb_hits,
    )


def ollama_status() -> dict:
    try:
        with urllib.request.urlopen(
            OLLAMA_BASE_URL + "/api/ps", timeout=1.2
        ) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
        names = [str(model.get("name", "")) for model in payload.get("models", [])]
        wanted_base = OLLAMA_MODEL.rsplit(":", 1)[0]
        loaded = any(
            name == OLLAMA_MODEL or name.rsplit(":", 1)[0] == wanted_base
            for name in names
        )
        return {
            "ok": True,
            "reachable": True,
            "loaded": loaded,
            "model": OLLAMA_MODEL,
        }
    except Exception:
        return {
            "ok": True,
            "reachable": False,
            "loaded": False,
            "model": OLLAMA_MODEL,
        }


def _warm_local_llm() -> None:
    for _ in range(20):
        if ollama_status().get("reachable"):
            break
        time.sleep(1.5)
    else:
        log("Ollama 尚未啟動，略過本機 9B 暖機。")
        return
    if ollama_status().get("loaded"):
        log(f"本機 9B 模型已在記憶體：{OLLAMA_MODEL}")
        return
    log("正在背景下暖機本機 9B 模型…")
    body = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": "請只回覆 OK"}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 2},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    try:
        request = urllib.request.Request(
            OLLAMA_BASE_URL + "/api/chat",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            response.read()
        log("本機 9B 暖機完成。")
    except Exception as exc:
        log(f"本機 9B 暖機失敗：{type(exc).__name__}")


def start_local_llm_warmup() -> None:
    threading.Thread(
        target=_warm_local_llm, name="local-llm-warmup", daemon=True
    ).start()


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", file=sys.stderr, flush=True)


def utf16_offsets(text: str) -> list[int]:
    """把 Python 字元索引轉成瀏覽器用的 UTF-16 索引。"""
    table = [0] * (len(text) + 1)
    total = 0
    for i, ch in enumerate(text):
        table[i] = total
        total += 2 if ord(ch) > 0xFFFF else 1
    table[len(text)] = total
    return table


class StanceEngine:
    def __init__(self) -> None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        # 本機有多核 CPU；16 條執行緒足以讓遮詞測試在幾秒內完成，也不開 GPU。
        torch.set_num_threads(max(1, min(16, os.cpu_count() or 8)))

        if not (MODEL_DIR / "config.json").is_file():
            raise FileNotFoundError(f"找不到模型：{MODEL_DIR}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR), local_files_only=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR), local_files_only=True
        ).eval()
        if self.model.config.num_labels != 2:
            raise RuntimeError("模型不是二分分類器。")

        self.mask_token_id = self.tokenizer.mask_token_id
        if self.mask_token_id is None:
            raise RuntimeError("Tokenizer 沒有 mask token。")

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, dict] = OrderedDict()

    def analyze(self, text: str) -> dict:
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached

            result = self._analyze_uncached(text)
            self._cache[text] = result
            if len(self._cache) > 64:
                self._cache.popitem(last=False)
            return result

    def _analyze_uncached(self, text: str) -> dict:
        torch = self.torch
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_MODEL_TOKENS,
            return_offsets_mapping=True,
            return_tensors=None,
        )
        ids = list(encoded["input_ids"])
        attention = list(encoded["attention_mask"])
        offsets = list(encoded["offset_mapping"])

        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.tensor([attention], dtype=torch.long)
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits[0]
            probs = torch.softmax(logits.float(), dim=-1).tolist()

        pred = 1 if probs[1] >= probs[0] else 0
        base_prob = float(probs[pred])
        n_tokens = len(ids)

        # 遮詞測試：逐一把內文 token 換成 [MASK]，看預測類別的機率掉多少。
        # 正 delta = 這個 token 支撐目前判定；負 delta = 拉向另一邊。
        masked_probs: list[float] = []
        inner_count = max(0, n_tokens - 2)
        if inner_count:
            repeated_ids = input_ids.repeat(inner_count, 1)
            repeated_mask = attention_mask.repeat(inner_count, 1)
            positions = torch.arange(inner_count)
            repeated_ids[positions, positions + 1] = self.mask_token_id

            pieces = []
            with torch.inference_mode():
                for start in range(0, inner_count, BATCH_SIZE):
                    batch_ids = repeated_ids[start : start + BATCH_SIZE]
                    batch_mask = repeated_mask[start : start + BATCH_SIZE]
                    batch_logits = self.model(
                        input_ids=batch_ids, attention_mask=batch_mask
                    ).logits
                    batch_probs = torch.softmax(batch_logits.float(), dim=-1)
                    pieces.append(batch_probs[:, pred])
            masked_probs = torch.cat(pieces).tolist()

        table = utf16_offsets(text)
        tokens = []
        max_end_py = 0
        for idx in range(1, max(1, n_tokens - 1)):
            start_py, end_py = int(offsets[idx][0]), int(offsets[idx][1])
            if end_py <= start_py:
                continue
            max_end_py = max(max_end_py, end_py)
            masked = float(masked_probs[idx - 1]) if inner_count else base_prob
            tokens.append(
                {
                    "text": text[start_py:end_py],
                    "start": table[start_py],
                    "end": table[end_py],
                    "delta": round(base_prob - masked, 4),
                    "masked": round(masked, 4),
                }
            )

        truncated = bool(text[max_end_py:].strip())
        label, label_key, label_full = LABELS[pred]
        other_label, _, other_full = LABELS[1 - pred]

        return {
            "ok": True,
            "text": text,
            "label": label,
            "label_key": label_key,
            "label_full": label_full,
            "other_label": other_label,
            "other_label_full": other_full,
            "pred": pred,
            "probs": {"green": round(probs[1], 4), "blue": round(probs[0], 4)},
            "confidence": round(base_prob, 4),
            "margin": round(abs(probs[1] - probs[0]), 4),
            "tokens": tokens,
            "truncated": truncated,
            "has_domain_cue": bool(POLITICAL_CUE.search(text)),
        }


class AppServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], engine: StanceEngine) -> None:
        self.engine = engine
        self.index_html = INDEX_FILE.read_bytes()
        self.icon_bytes = ICON_FILE.read_bytes() if ICON_FILE.is_file() else b""
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server_version = "StanceDemo/1.0"

    def log_message(self, fmt: str, *args) -> None:  # 不寫存取日誌（含輸入）
        return

    def _send_bytes(
        self, status: int, body: bytes, content_type: str, head_only: bool = False
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _authorized_action_request(self) -> bool:
        if self.headers.get("X-Stance-Demo") == "1":
            return True
        self._send_json(403, {"ok": False, "error": "這個請求不是從本機小站送出的。"})
        return False

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_bytes(200, self.server.index_html, "text/html; charset=utf-8")
            return
        if path == "/favicon.ico" and self.server.icon_bytes:
            self._send_bytes(
                200,
                self.server.icon_bytes,
                "image/x-icon",
                head_only=False,
            )
            return
        if path == "/api/health":
            self._send_json(200, {"ok": True, "app": APP_ID, "ready": True})
            return
        if path == "/api/llm_status":
            self._send_json(200, ollama_status())
            return
        if path == "/api/kb":
            try:
                self._send_json(200, load_database(KB_FILE))
            except Exception:
                log("讀取外接知識庫失敗。")
                self._send_json(
                    200,
                    {
                        "ok": False,
                        "file": KB_FILE.name,
                        "updated_at": "",
                        "description": "",
                        "count": 0,
                        "entries": [],
                    },
                )
            return
        self._send_json(404, {"ok": False, "error": "找不到這個頁面。"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in (
            "/api/analyze",
            "/api/classify_cloud",
            "/api/classify_local_llm",
            "/api/shutdown",
        ):
            self._send_json(404, {"ok": False, "error": "找不到這個頁面。"})
            return
        if not self._authorized_action_request():
            return

        if path == "/api/shutdown":
            self._send_json(200, {"ok": True})
            log("收到關閉要求，小站休息。")

            def stop() -> None:
                time.sleep(0.25)
                self.server.shutdown()

            threading.Thread(target=stop, daemon=True).start()
            return

        payload = self._read_json_body()
        if payload is None:
            return

        text = payload.get("text")
        if not isinstance(text, str):
            self._send_json(400, {"ok": False, "error": "請送上一句文字。"})
            return
        text = text.strip()
        if not text:
            self._send_json(
                400, {"ok": False, "error": "先貼上一句發言，或點個示範。"}
            )
            return
        if len(text) > MAX_TEXT_CHARS:
            self._send_json(
                400,
                {"ok": False, "error": f"最多 {MAX_TEXT_CHARS} 個字，請先縮短一點。"},
            )
            return

        if path == "/api/classify_cloud":
            base_url = payload.get("base_url")
            model = payload.get("model")
            api_key = payload.get("api_key")
            thinking_raw = payload.get("thinking", True)
            if not isinstance(base_url, str) or not isinstance(model, str) or not isinstance(api_key, str):
                self._send_json(
                    400,
                    {"ok": False, "error": "API 模式要先填 Base URL、模型名稱和金鑰。"},
                )
                return
            base_url = base_url.strip()
            model = model.strip()
            api_key = api_key.strip()
            if not base_url or not model or not api_key:
                self._send_json(
                    400,
                    {"ok": False, "error": "API 模式要先填 Base URL、模型名稱和金鑰。"},
                )
                return
            if len(base_url) > 500 or len(model) > 200 or len(api_key) > 1000:
                self._send_json(
                    400,
                    {"ok": False, "error": "API 設定其中一欄太長了，請檢查一下。"},
                )
                return
            thinking = thinking_raw is not False and thinking_raw != 0
            status, result = call_cloud_classifier(
                text, base_url, model, api_key, bool(thinking)
            )
            self._send_json(status, result)
            return

        if path == "/api/classify_local_llm":
            status, result = call_local_llm(text)
            self._send_json(status, result)
            return

        try:
            result = self.server.engine.analyze(text)
        except Exception:  # 不把輸入文字寫進日誌
            log("分析時發生錯誤：\n" + traceback.format_exc(limit=6))
            self._send_json(
                500, {"ok": False, "error": "模型這次沒有回覆，請再試一次。"}
            )
            return

        self._send_json(200, result)

    def _read_json_body(self) -> dict | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(400, {"ok": False, "error": "送來的內容大小不對。"})
            return None
        try:
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"ok": False, "error": "送來的內容格式不對。"})
            return None
        if not isinstance(payload, dict):
            self._send_json(400, {"ok": False, "error": "送來的內容格式不對。"})
            return None
        return payload


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="政黑立場小站本地伺服器")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (1 <= args.port <= 65535):
        log("連接埠必須在 1–65535 之間。")
        return 2

    try:
        log("正在載入本地 BERT 模型…")
        engine = StanceEngine()
        server = AppServer(("127.0.0.1", args.port), engine)
    except Exception:
        log("啟動失敗：\n" + traceback.format_exc())
        return 1

    log(f"小站已就緒：http://127.0.0.1:{args.port}")
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        log("小站已關閉。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
