"""One-command launcher for the VortexGrad 3D Web Observatory."""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import webbrowser


def ensure_dist(web_dir: Path) -> Path:
    dist_dir = web_dir / "dist"
    if (dist_dir / "index.html").exists():
        return dist_dir

    npm_cmd = shutil.which("npm")
    if npm_cmd is None:
        raise RuntimeError("web/dist is not built and `npm` was not found on PATH.")

    if not (web_dir / "node_modules").exists():
        print("Installing web dependencies (`npm install`)...")
        subprocess.run([npm_cmd, "install"], cwd=web_dir, check=True)

    print("Building production bundle (`npm run build`)...")
    subprocess.run([npm_cmd, "run", "build"], cwd=web_dir, check=True)
    return dist_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the VortexGrad 3D Web Observatory locally.")
    parser.add_argument("--port", type=int, default=4173)
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the system browser.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    dist_dir = ensure_dist(root / "web")

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(dist_dir))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"VortexGrad 3D Observatory running at {url} (Ctrl+C to stop)")

    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
