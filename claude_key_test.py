#!/usr/bin/env python3
"""
Simple Claude API key tester.

Usage:
    - Set environment variable `CLAUDE_API_KEY`, place it in a `.env` file, or pass `--key`.
    - Run: python claude_key_test.py --key YOUR_KEY

This script will attempt to load a `.env` file (simple KEY=VALUE parser)
before reading the environment. No external dependency is required for `.env`
parsing. It sends a tiny completion request to Anthropic's /v1/complete
endpoint and reports whether the API key appears valid.
"""
import os
import sys
import argparse
import json
import re

try:
    import requests
except Exception:
    print("The 'requests' package is required. Install with: pip install requests")
    sys.exit(2)


API_URL = "https://api.anthropic.com/v1/complete"
MESSAGES_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


def check_key(
    key: str,
    model: str = "claude-opus-4-6",
    anthropic_version: str = None, # type: ignore
    save_response: str = None, # type: ignore
) -> int:
    if not anthropic_version:
        anthropic_version = os.getenv("ANTHROPIC_VERSION", DEFAULT_ANTHROPIC_VERSION)
    headers = {"x-api-key": key, "Content-Type": "application/json", "anthropic-version": anthropic_version}
    # Use Messages API (recommended). Send a minimal user message and request a short reply.
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK if the key works. Only respond with OK."}],
        "max_tokens": 16,
    }

    try:
        r = requests.post(MESSAGES_API_URL, headers=headers, json=payload, timeout=10)
    except requests.exceptions.RequestException as e:
        print(f"Network/error contacting API: {e}")
        return 2

    # 200 likely means valid key (or at least accepted). Show response for clarity.
    if r.status_code == 200:
        try:
            data = r.json()
        except Exception:
            print("Received 200 but failed to parse JSON response.")
            print(r.text[:1000])
            return 0

        # Print a brief summary and extract assistant text if present
        print("Status: 200 OK — request accepted.")
        # Response shape: message object with 'content' list of {'type':'text','text':...}
        content = data.get("content") or data.get("message", {}).get("content") if isinstance(data, dict) else None
        text_snippet = None
        if isinstance(content, list) and content:
            parts = []
            for c in content:
                if isinstance(c, dict) and "text" in c:
                    parts.append(c["text"])
                else:
                    parts.append(str(c))
            text_snippet = "\n".join(parts)
        elif isinstance(content, str):
            text_snippet = content

        print("Response snippet:")
        if text_snippet:
            print(text_snippet)
        else:
            print(json.dumps(data)[:1000])

        # Optionally save full JSON response to file for inspection
        if save_response:
            try:
                parent = os.path.dirname(save_response)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(save_response, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=2)
                print(f"Full JSON response saved to: {save_response}")
            except Exception as e:
                print(f"Failed to save response to {save_response}: {e}")

        # Improved positive-confirmation detection using regex (word boundaries)
        is_positive = False
        if text_snippet:
            tl = text_snippet.lower()
            # match standalone ok/okay or words indicating validity/acceptance
            positive_patterns = [
                r"\bok\b",
                r"\bokay\b",
                r"works",
                r"valid",
                r"accepted",
                r"appears valid",
                r"confirmed",
                r"yes\b",
            ]
            for pat in positive_patterns:
                if re.search(pat, tl):
                    is_positive = True
                    break

        if is_positive:
            print("\nSummary: Positive confirmation detected in assistant response.")
        else:
            print("\nSummary: No explicit positive confirmation detected, but request was accepted (HTTP 200).")

        return 0
    else:
        print(f"Non-200 response: {r.status_code}")
        # Try to show body
        text = r.text
        try:
            j = r.json()
            print(json.dumps(j, indent=2))
        except Exception:
            print(text[:1000])
        return 1


def main():
    p = argparse.ArgumentParser(description="Test if an Anthropic Claude API key is valid")
    p.add_argument("--key", help="Claude API key (or set CLAUDE_API_KEY env var)")
    p.add_argument("--env-file", default=".env", help="Path to .env file to load (default: .env)")
    p.add_argument("--model", default="claude-opus-4-6", help="Model name (default: claude-opus-4-6)")
    p.add_argument(
        "--anthropic-version",
        default=None,
        help=(
            "Anthropic API version header (default: "
            f"{DEFAULT_ANTHROPIC_VERSION})"
        ),
    )
    p.add_argument(
        "--save-response",
        default="test/claude-example-response.json",
        help=(
            "Path to save full JSON response. "
            "Default: test/claude-example-response.json"
        ),
    )
    args = p.parse_args()

    # Attempt to load .env if present
    env_path = args.env_file
    if env_path:
        try:
            _load_dotenv(env_path)
        except Exception:
            # ignore loading errors; we'll still check existing env
            pass

    key = args.key or os.getenv("CLAUDE_API_KEY")
    anthropic_version = args.anthropic_version or os.getenv("ANTHROPIC_VERSION") or DEFAULT_ANTHROPIC_VERSION
    if not key:
        print("No API key provided. Use --key or set CLAUDE_API_KEY environment variable.")
        sys.exit(2)

    code = check_key(key, model=args.model, anthropic_version=anthropic_version, save_response=args.save_response)
    if code == 0:
        print("API key appears valid (or request accepted).")
    elif code == 1:
        print("API request failed — key may be invalid or quota exceeded.")
    else:
        print("Network or other error occurred.")

    sys.exit(code)


def _load_dotenv(path: str) -> dict:
    """Simple .env loader: parse KEY=VALUE lines and set in os.environ.

    Returns a dict of keys loaded. Ignores lines starting with # and blank lines.
    """
    loaded = {}
    if not path:
        return loaded

    # try relative to cwd first, then as absolute
    candidates = [path]
    if not os.path.isabs(path):
        candidates.insert(0, os.path.join(os.getcwd(), path))

    for p in candidates:
        if not os.path.exists(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    os.environ.setdefault(k, v)
                    loaded[k] = v
            return loaded
        except Exception:
            continue
    return loaded


if __name__ == "__main__":
    main()
