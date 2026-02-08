#!/usr/bin/env python3
"""
Simple OpenAI API key tester.

Usage:
  - Set environment variable `OPENAI_API_KEY`, place it in a `.env` file, or pass `--key`.
  - Run: python openai_key_test.py --key YOUR_KEY

This script sends a minimal chat completion request to OpenAI's
`/v1/chat/completions` endpoint and reports whether the API key appears valid.
It will optionally save the full JSON response to `test/openai-example-response.json`.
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


OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-5.2"


def check_key(
    key: str,
    model: str = DEFAULT_MODEL,
    save_response: str = None, # type: ignore
) -> int:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Say OK if the key works. Only respond with OK."}
        ],
        "temperature": 0,
    }

    # Some newer models (GPT-5 family) expect 'max_completion_tokens' instead
    # of the older 'max_tokens' parameter. Choose the right param name
    # based on model string (autodetect) but allow explicit override later.
    token_param = "max_tokens"
    if isinstance(model, str) and model.startswith("gpt-5"):
        token_param = "max_completion_tokens"

    payload[token_param] = 16

    try:
        r = requests.post(OPENAI_API_URL, headers=headers, json=payload, timeout=10)
    except requests.exceptions.RequestException as e:
        print(f"Network/error contacting API: {e}")
        return 2

    if r.status_code == 200:
        try:
            data = r.json()
        except Exception:
            print("Received 200 but failed to parse JSON response.")
            print(r.text[:1000])
            return 0

        print("Status: 200 OK — request accepted.")

        # Extract assistant text from common OpenAI response shape
        text_snippet = None
        try:
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message") or {}
                # message may have 'content' or 'content' may be a dict/list depending on API
                if isinstance(msg, dict):
                    content = msg.get("content") or msg.get("content")
                    if isinstance(content, str):
                        text_snippet = content
                # fallback: try choices[0].get('text')
                if not text_snippet:
                    text_snippet = choices[0].get("text")
        except Exception:
            text_snippet = None

        print("Response snippet:")
        if text_snippet:
            print(text_snippet)
        else:
            print(json.dumps(data)[:1000])

        # Optionally save full JSON response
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

        # Detect positive confirmation
        is_positive = False
        if text_snippet:
            tl = text_snippet.lower()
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
        try:
            j = r.json()
            print(json.dumps(j, indent=2))
        except Exception:
            print(r.text[:1000])
        return 1


def _load_dotenv(path: str) -> dict:
    """Simple .env loader: parse KEY=VALUE lines and set in os.environ."""
    loaded = {}
    if not path:
        return loaded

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


def main():
    p = argparse.ArgumentParser(description="Test if an OpenAI API key is valid")
    p.add_argument("--key", help="OpenAI API key (or set OPENAI_API_KEY env var)")
    p.add_argument("--env-file", default=".env", help="Path to .env file to load (default: .env)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL})")
    p.add_argument(
        "--save-response",
        default="test/openai-example-response.json",
        help=(
            "Path to save full JSON response. "
            "Default: test/openai-example-response.json"
        ),
    )
    args = p.parse_args()

    if args.env_file:
        try:
            _load_dotenv(args.env_file)
        except Exception:
            pass

    key = args.key or os.getenv("OPENAI_API_KEY")
    if not key:
        print("No API key provided. Use --key or set OPENAI_API_KEY environment variable.")
        sys.exit(2)

    code = check_key(key, model=args.model, save_response=args.save_response)
    if code == 0:
        print("API key appears valid (or request accepted).")
    elif code == 1:
        print("API request failed — key may be invalid or quota exceeded.")
    else:
        print("Network or other error occurred.")

    sys.exit(code)


if __name__ == "__main__":
    main()
