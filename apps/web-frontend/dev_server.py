"""ODPlatform Web 前端开发服务器（便捷入口）。

直接运行:  python dev_server.py
通过 CLI:   odp-web-dev
"""

from __future__ import annotations

from odp_web_frontend.server import main

if __name__ == "__main__":
    main()
