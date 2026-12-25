"""Double-click launcher for the isolated MyChat demo on Windows."""

from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def ready(port: int) -> bool:
    connection = HTTPConnection(HOST, port, timeout=2)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        if response.status != 200 or "脚本演示".encode() not in response.read(128_000):
            raise RuntimeError(f"端口 {port} 已被其他程序占用。")
        connection.request("GET", "/health/ready")
        response = connection.getresponse()
        return response.status == 200 and json.loads(response.read())["status"] == "ready"
    finally:
        connection.close()


def port_free(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
        return True


def ensure_demo(port: int = 8025) -> str:
    process = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if port_free(port):
            if process is None:
                python = Path(sys.executable).with_name("python.exe")
                process = subprocess.Popen(
                    [str(python), "-B", "scripts/demo_portfolio.py", "--sample", "--port", str(port)],
                    cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            elif process.poll() is not None:
                raise RuntimeError("演示启动失败，请检查项目的 Python 环境。")
        else:
            try:
                if ready(port):
                    return f"http://{HOST}:{port}/"
            except (ConnectionRefusedError, TimeoutError):
                pass
        time.sleep(0.3)
    raise RuntimeError(f"演示服务尚未就绪，请稍后再试。端口 {port}")


if __name__ == "__main__":
    try:
        address = ensure_demo()
        if not webbrowser.open(address):
            raise RuntimeError(f"请在浏览器打开 {address}")
    except (OSError, HTTPException, RuntimeError, ValueError, KeyError) as exc:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, str(exc), "MyChat 演示版", 0x10)
