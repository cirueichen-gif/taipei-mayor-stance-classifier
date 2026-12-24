#!/usr/bin/env python3
"""零依賴政治背景知識檢索：依 entity/aliases 命中，回傳可注入提示詞的文字。

詞典可隨時修改 entities.json（不必重訓）；本模組依檔案 mtime 自動重載。
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_KB_NAME = "entities.json"
MAX_ENTRIES = 6

_CACHE: dict[str, object] = {
    "path": None,
    "mtime_ns": None,
    "entries": [],
    "meta": {},
}


def _resolve_kb_path(kb_path: str | Path) -> Path:
    path = Path(kb_path)
    if not path.is_absolute():
        cwd_candidate = (Path.cwd() / path).resolve()
        if cwd_candidate.is_file():
            path = cwd_candidate
        else:
            # 以模組所在資料夾為基準，避免從其他工作目錄呼叫時找不到 entities.json。
            path = Path(__file__).resolve().parent / path
    return path


def _normalise_entry(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    if item.get("enabled", True) is False:
        return None
    entity = str(item.get("entity", "")).strip()
    if not entity:
        return None
    aliases = []
    for alias in item.get("aliases", []) or []:
        alias = str(alias).strip()
        # 單字泛詞（例如「黨」）容易誤命中，直接忽略。
        if len(alias) >= 2 and alias.casefold() != entity.casefold() and alias not in aliases:
            aliases.append(alias)
    return {
        "id": str(item.get("id", entity)).strip(),
        "type": str(item.get("type", "person")).strip().lower() or "person",
        "entity": entity,
        "aliases": aliases,
        "camp": str(item.get("camp", "")).strip(),
        "context": str(item.get("context", "")).strip(),
        "priority": int(item.get("priority", 5) or 5),
        "enabled": True,
    }


def _load_database(path: Path) -> tuple[list[dict], dict]:
    if not path.is_file():
        return [], {}
    stat = path.stat()
    cached_path = _CACHE.get("path")
    if (
        cached_path == str(path)
        and _CACHE.get("mtime_ns") == stat.st_mtime_ns
        and isinstance(_CACHE.get("entries"), list)
        and isinstance(_CACHE.get("meta"), dict)
    ):
        return _CACHE["entries"], _CACHE["meta"]  # type: ignore[return-value]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], {}
    if isinstance(payload, dict):
        raw_entries = payload.get("entries", [])
        meta = {
            "updated_at": str(payload.get("updated_at", "") or ""),
            "description": str(payload.get("description", "") or ""),
        }
    else:
        raw_entries = payload
        meta = {}
    if not isinstance(raw_entries, list):
        raw_entries = []

    entries: list[dict] = []
    seen_ids: set[str] = set()
    for item in raw_entries:
        entry = _normalise_entry(item)
        if entry is None or entry["id"] in seen_ids:
            continue
        seen_ids.add(entry["id"])
        entries.append(entry)

    _CACHE.update(
        {
            "path": str(path),
            "mtime_ns": stat.st_mtime_ns,
            "entries": entries,
            "meta": meta,
        }
    )
    return entries, meta


def _load_entries(path: Path) -> list[dict]:
    entries, _ = _load_database(path)
    return entries


def load_database(kb_path: str | Path = DEFAULT_KB_NAME) -> dict:
    """回傳整份外接知識庫（詞條＋更新時間），給小站的資料庫檢視用。"""
    path = _resolve_kb_path(kb_path)
    if not path.is_file():
        return {
            "ok": False,
            "file": path.name,
            "updated_at": "",
            "description": "",
            "count": 0,
            "entries": [],
        }
    entries, meta = _load_database(path)
    return {
        "ok": True,
        "file": path.name,
        "updated_at": meta.get("updated_at", ""),
        "description": meta.get("description", ""),
        "count": len(entries),
        "entries": entries,
    }


def _format_entry(entry: dict) -> str:
    aliases = "、".join(entry["aliases"])
    alias_part = f"（別名：{aliases}）" if aliases else ""
    if entry["type"] in {"event", "term"}:
        camp = entry["camp"].rstrip("。")
        lead = f"【{camp}】" if camp else ""
        return f"- {entry['entity']}{alias_part}：{lead}{entry['context']}"
    camp = entry["camp"].rstrip("。")
    return f"- {entry['entity']}{alias_part}：立場屬{camp}。{entry['context']}"


def retrieve_with_hits(
    text: str, kb_path: str | Path = DEFAULT_KB_NAME
) -> tuple[str, list[dict]]:
    """掃描文字是否命中詞條；回傳格式化背景知識與命中的詞條摘要。"""
    if not isinstance(text, str) or not text.strip():
        return "", []
    path = _resolve_kb_path(kb_path)
    entries = _load_entries(path)
    if not entries:
        return "", []

    haystack = text.casefold()
    hits: list[tuple[int, int, int, dict]] = []
    for order, entry in enumerate(entries):
        matched_at = None
        for term in [entry["entity"], *entry["aliases"]]:
            pos = haystack.find(term.casefold())
            if pos != -1:
                matched_at = pos if matched_at is None else min(matched_at, pos)
        if matched_at is not None:
            hits.append((-entry["priority"], matched_at, order, entry))

    if not hits:
        return "", []
    hits.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen = [item[3] for item in hits[:MAX_ENTRIES]]
    lines = [_format_entry(entry) for entry in chosen]
    matched = [
        {
            "id": entry["id"],
            "entity": entry["entity"],
            "type": entry["type"],
            "camp": entry["camp"],
        }
        for entry in chosen
    ]
    return "【參考背景知識】\n" + "\n".join(lines), matched


def retrieve_context(
    text: str, kb_path: str | Path = DEFAULT_KB_NAME
) -> str:
    """掃描文字是否命中詞條；命中時回傳格式化背景知識，否則回傳空字串。"""
    context, _ = retrieve_with_hits(text, kb_path)
    return context


def retrieve_semantic_context(
    text: str, kb_path: str | Path = DEFAULT_KB_NAME
) -> str:
    """預留語意檢索介面；本階段不啟用，未來可串 qwen3-embedding:0.6b。"""
    return ""


if __name__ == "__main__":
    import sys

    sample = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    print(retrieve_context(sample))
