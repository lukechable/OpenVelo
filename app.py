"""
OpenVelo Studio: main application entry point.

Run directly with:
    python app.py
"""
import argparse
import ipaddress
import os
import secrets
import webbrowser

import uvicorn


def _is_loopback(host):
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host.strip('[]')).is_loopback
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description="OpenVelo: open-source video bike fitting")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Port to bind (default: 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--reload", action="store_true", help="Enable live auto-reload for development")
    args = parser.parse_args()

    browse_host = args.host
    query = ""
    if not _is_loopback(args.host):
        # Reachable from other machines: require an access token and accept any Host name
        # (the token, not the Host header, is what protects the studio then).
        token = os.environ.get("OPENVELO_TOKEN") or secrets.token_urlsafe(24)
        os.environ["OPENVELO_TOKEN"] = token
        os.environ.setdefault("OPENVELO_ALLOWED_HOSTS", "*")
        query = f"/?token={token}"
        if args.host in ("0.0.0.0", "::"):
            browse_host = "localhost"
    if ":" in browse_host and not browse_host.startswith("["):
        browse_host = f"[{browse_host}]"

    url = f"http://{browse_host}:{args.port}{query}"
    print(f"\n  OpenVelo is running at {url}")
    if query:
        print("  Share this link only with people who should see your fits; it contains the access token.")
    print("  Press Ctrl+C to stop.\n")

    if not args.no_browser:
        import threading
        import time

        def open_url():
            time.sleep(1.2)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=open_url, daemon=True).start()

    uvicorn.run("src.web.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
