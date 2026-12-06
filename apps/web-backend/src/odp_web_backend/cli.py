from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.getenv("ODP_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("ODP_WEB_PORT", "8000"))
    print(f"ODPlatform Web: http://{host}:{port}/")
    uvicorn.run("odp_web_backend.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
