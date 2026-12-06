"""ODPlatform Web 前端开发服务器。

提供静态文件服务 + 健康检查 + 远程关闭接口，
供本地开发和演示使用。
"""

from __future__ import annotations

import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    """自定义请求处理器，增加 /__health__ 和 /__shutdown__ 端点。"""

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/__shutdown__":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write("shutting down".encode("utf-8"))

            # 让响应先发出去，再优雅退出
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/__health__":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write("ok".encode("utf-8"))
            return
        return super().do_GET()


def _find_web_root() -> Path:
    """定位 web 前端静态文件根目录。

    静态文件 (index.html, assets/) 与 server.py 同在一个包目录下，
    因此直接返回当前模块所在目录即可。
    """
    return Path(__file__).resolve().parent


def main(host: str = "127.0.0.1", port: int = 5173) -> None:
    """启动 ODPlatform Web 前端开发服务器。

    Args:
        host: 绑定地址，默认 127.0.0.1
        port: 监听端口，默认 5173
    """
    web_root = _find_web_root()
    os.chdir(web_root)
    print(f"ODPlatform Web 前端已启动: http://{host}:{port}/ (Ctrl+C 停止)")
    print(f"  服务目录: {web_root}")

    httpd = ThreadingHTTPServer((host, port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")
        httpd.shutdown()
