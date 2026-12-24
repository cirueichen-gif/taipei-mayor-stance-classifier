#!/usr/bin/env python3
"""桌面捷徑入口：已開著就只開網頁，沒開就隱藏啟動伺服器。"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
APP_FILE = APP_DIR / "app.py"
LOG_FILE = APP_DIR / "server.log"
OLLAMA_LOG = APP_DIR / "ollama.log"
HOST = "127.0.0.1"
PORTS = range(8765, 8776)
APP_ID = "stance-demo"
STARTUP_TIMEOUT = 120.0
OLLAMA_BASE = f"http://{HOST}:11434"
OLLAMA_MODELS = r"K:\FishHome-Models\ollama"
OLLAMA_MODEL = os.environ.get("STANCE_OLLAMA_MODEL", "qwen35-9b-stance:latest")
OLLAMA_EXE = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    / "Programs"
    / "Ollama"
    / "ollama.exe"
)


def log_line(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] launcher: {message}\n")


def is_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://{HOST}:{port}/api/health", timeout=0.7
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
            return bool(data.get("ok") and data.get("app") == APP_ID and data.get("ready"))
    except Exception:
        return False


def find_ready_port() -> int | None:
    for port in PORTS:
        if is_ready(port):
            return port
    return None


def port_is_free(port: int) -> bool:
    # 同時檢查 Windows 是否把這個埠保留給其他程式。
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((HOST, port))
        return True
    except OSError:
        return False


def show_error(message: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, message, "政黑立場小站", 0x10)
    except Exception:
        pass


def ollama_is_up() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_BASE + "/api/tags", timeout=0.8) as response:
            return response.status == 200
    except Exception:
        return False


def ensure_ollama() -> None:
    if ollama_is_up():
        return
    if not OLLAMA_EXE.is_file():
        log_line("找不到 Ollama 執行檔，本地 9B 模式可能無法使用。")
        return
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = OLLAMA_MODELS
    env["OLLAMA_HOST"] = f"{HOST}:11434"
    env["OLLAMA_KEEP_ALIVE"] = "30m"
    flags = (
        subprocess.DETACHED_PROCESS
        | subprocess.CREATE_NEW_PROCESS_GROUP
        | subprocess.CREATE_NO_WINDOW
    )
    try:
        log_line("背景啟動 Ollama（K 槽模型）")
        with open(OLLAMA_LOG, "a", encoding="utf-8") as log_handle:
            log_handle.write("\n")
            log_handle.flush()
            subprocess.Popen(
                [str(OLLAMA_EXE), "serve"],
                cwd=str(APP_DIR),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                creationflags=flags,
                close_fds=True,
            )
    except OSError as exc:
        log_line(f"啟動 Ollama 失敗：{type(exc).__name__}")
        return
    deadline = time.time() + 20.0
    while time.time() < deadline:
        if ollama_is_up():
            log_line("Ollama 已就緒。")
            return
        time.sleep(0.4)
    log_line("Ollama 啟動等待逾時。")


def preload_stance_model() -> None:
    """把訓練好的立場 9B 先載進顯存，讓頁面一開就能直接判斷。"""
    deadline = time.time() + 20.0
    while time.time() < deadline and not ollama_is_up():
        time.sleep(0.4)
    if not ollama_is_up():
        log_line("Ollama 尚未就緒，這次不預載 9B。")
        return
    body = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": "請只回覆 OK"}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 2},
        "keep_alive": "30m",
    }
    request = urllib.request.Request(
        OLLAMA_BASE + "/api/chat",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    started = time.time()
    try:
        log_line(f"預載立場 9B 模型（{OLLAMA_MODEL}）")
        with urllib.request.urlopen(request, timeout=300) as response:
            response.read()
        log_line(f"立場 9B 模型已就緒（{time.time() - started:.1f} 秒）。")
    except urllib.error.HTTPError as exc:
        log_line(f"預載 9B 失敗：HTTP {exc.code}")
    except Exception as exc:
        log_line(f"預載 9B 失敗：{type(exc).__name__}")


def start_model_preload() -> None:
    threading.Thread(
        target=preload_stance_model, name="stance-model-preload", daemon=False
    ).start()


def open_browser(port: int) -> None:
    webbrowser.open(f"http://{HOST}:{port}/")


def wait_for_existing_launch() -> None:
    deadline = time.time() + STARTUP_TIMEOUT
    while time.time() < deadline:
        port = find_ready_port()
        if port is not None:
            open_browser(port)
            return
        time.sleep(0.3)


def main() -> int:
    # 防止連按兩次時同時啟動兩份模型。
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    mutex = kernel32.CreateMutexW(None, False, "Local\\FishHomeStanceDemoLauncher")
    already_launching = ctypes.get_last_error() == 183
    if already_launching:
        wait_for_existing_launch()
        return 0

    try:
        ensure_ollama()
        start_model_preload()
        ready = find_ready_port()
        if ready is not None:
            open_browser(ready)
            return 0

        port = next((candidate for candidate in PORTS if port_is_free(candidate)), None)
        if port is None:
            show_error("小站需要的連接埠都被佔用了。\n請關掉一些程式後再試。")
            return 1
        if not APP_FILE.is_file():
            show_error(f"找不到小站程式：\n{APP_FILE}")
            return 1

        log_line(f"啟動小站（port {port}）")
        flags = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
        with open(LOG_FILE, "a", encoding="utf-8") as log_handle:
            log_handle.write("\n")
            log_handle.flush()
            process = subprocess.Popen(
                [sys.executable, str(APP_FILE), "--port", str(port)],
                cwd=str(APP_DIR),
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                creationflags=flags,
                close_fds=True,
            )

        deadline = time.time() + STARTUP_TIMEOUT
        while time.time() < deadline:
            if is_ready(port):
                log_line("小站已就緒。")
                open_browser(port)
                return 0
            if process.poll() is not None:
                break
            time.sleep(0.3)

        log_line("啟動逾時或程序提前結束。")
        show_error(
            "小站沒有成功啟動。\n"
            f"請看記錄檔：{LOG_FILE}\n"
            "通常是模型檔案不完整，或 Python 套件跑掉了。"
        )
        return 1
    finally:
        kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
