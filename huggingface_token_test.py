#!/usr/bin/env python3
"""Minimal Hugging Face token tester.

- Reads token from .env (HF_TOKEN)
- Calls Hugging Face whoami endpoint
- Optionally checks access to a model repo (useful for diarization gated models)
- Saves JSON response to test/ by default

Usage:
  python huggingface_token_test.py
  python huggingface_token_test.py --model pyannote/speaker-diarization-3.1
  python huggingface_token_test.py --env-file .env --save-response test/hf-whoami.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import requests  # type: ignore


def _load_dotenv(env_path: Path) -> None:
    """Tiny .env loader (no extra deps). Existing env vars win."""
    if not env_path.exists() or not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        # Strip inline comments for unquoted values: KEY=value # comment
        if value and not (value.startswith('"') or value.startswith("'")):
            if " #" in value:
                value = value.split(" #", 1)[0].strip()
            elif "\t#" in value:
                value = value.split("\t#", 1)[0].strip()

        # Strip surrounding quotes
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]

        if key and key not in os.environ:
            os.environ[key] = value


def _get_hf_token() -> Optional[str]:
    token = (os.getenv("HF_TOKEN") or "").strip()
    return token or None


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def hf_whoami(token: str, base_url: str, timeout_s: float) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/whoami-v2"
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(url, headers=headers, timeout=timeout_s)
    return {
        "url": url,
        "status_code": resp.status_code,
        "ok": resp.ok,
        "headers": dict(resp.headers),
        "json": (resp.json() if resp.headers.get("content-type", "").startswith("application/json") else None),
        "text": (resp.text if not resp.headers.get("content-type", "").startswith("application/json") else None),
    }


def hf_model_info(token: str, base_url: str, repo_id: str, timeout_s: float) -> Dict[str, Any]:
    # Public endpoint but gated repos require auth header.
    url = f"{base_url.rstrip('/')}/api/models/{repo_id}"
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(url, headers=headers, timeout=timeout_s)
    payload: Any
    try:
        payload = resp.json()
    except Exception:
        payload = None
    return {
        "url": url,
        "repo_id": repo_id,
        "status_code": resp.status_code,
        "ok": resp.ok,
        "json": payload,
        "text": (resp.text if payload is None else None),
    }


def hf_can_download_pipeline_config(token: str, repo_id: str) -> Dict[str, Any]:
    """Try to download config.yaml from a HF repo using huggingface_hub.

    This is a better indicator for gated access than /api/models.
    """
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception as e:
        return {
            "ok": False,
            "error": f"huggingface_hub not available: {type(e).__name__}: {e}",
        }

    filename = "config.yaml"
    try:
        try:
            path = hf_hub_download(repo_id, filename, repo_type="model", token=token)
        except TypeError:
            # Backward compat with older huggingface_hub
            path = hf_hub_download(repo_id, filename, repo_type="model", use_auth_token=token)
        return {
            "ok": True,
            "repo_id": repo_id,
            "filename": filename,
            "path": str(path),
        }
    except Exception as e:
        return {
            "ok": False,
            "repo_id": repo_id,
            "filename": filename,
            "error": f"{type(e).__name__}: {e}",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Hugging Face token (whoami + optional model access).")
    parser.add_argument("--env-file", default=".env", help="Path ke file .env (default: .env)")
    parser.add_argument("--base-url", default="https://huggingface.co", help="Base URL HF (default: https://huggingface.co)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout request detik (default: 30)")
    parser.add_argument("--model", default=None, help="Opsional: repo model untuk dicek aksesnya, mis. pyannote/speaker-diarization-3.1")
    parser.add_argument(
        "--save-response",
        default=str(Path("test") / "huggingface-example-response.json"),
        help="Simpan response JSON (default: test/huggingface-example-response.json)",
    )

    args = parser.parse_args()

    _load_dotenv(Path(args.env_file))

    token = _get_hf_token()
    if not token:
        print("❌ Token Hugging Face tidak ditemukan. Set: HF_TOKEN")
        return 2

    base_url = args.base_url
    timeout_s = float(args.timeout)

    result: Dict[str, Any] = {
        "base_url": base_url,
        "whoami": hf_whoami(token, base_url, timeout_s),
    }

    if args.model:
        result["model_info"] = hf_model_info(token, base_url, args.model, timeout_s)
        result["pipeline_config_download"] = hf_can_download_pipeline_config(token, args.model)

    save_path = Path(args.save_response)
    _save_json(save_path, result)

    whoami = result["whoami"]
    ok = bool(whoami.get("ok"))

    if ok:
        user = None
        whoami_json = whoami.get("json") or {}
        if isinstance(whoami_json, dict):
            user = whoami_json.get("name") or whoami_json.get("user")
        print("✅ HF token OK")
        if user:
            print(f"   user: {user}")
    else:
        print("❌ HF token INVALID / tidak punya akses")
        print(f"   status: {whoami.get('status_code')}")

    if args.model and "model_info" in result:
        mi = result["model_info"]
        dl = result.get("pipeline_config_download") or {}

        if dl.get("ok"):
            print(f"✅ Akses model OK (download config.yaml): {args.model}")
        else:
            print(f"⚠️  Akses model gagal/terbatas (tidak bisa download config.yaml): {args.model}")
            if isinstance(mi, dict) and mi.get("status_code") is not None:
                print(f"   /api/models status: {mi.get('status_code')}")
            err = dl.get("error")
            if err:
                print(f"   detail: {err}")
            print("   Jika ini gated, buka halaman model di Hugging Face lalu 'Request access' / 'Agree and access'.")

    print(f"💾 Response disimpan: {save_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
