import sys
import os
import subprocess
import requests # type: ignore
try:
    from faster_whisper import WhisperModel # type: ignore
except Exception:  # pragma: no cover
    WhisperModel = None  # type: ignore
from dotenv import load_dotenv # type: ignore
from datetime import datetime
import argparse
import tempfile
import shutil
from functools import lru_cache
import atexit
from pathlib import Path

# Load environment variables dari .env (robust: relative to this file)
_dotenv_path = Path(__file__).resolve().parent / ".env"
if _dotenv_path.exists():
    load_dotenv(dotenv_path=_dotenv_path)
else:
    load_dotenv()

# Ambil konfigurasi API dari env
API_PROVIDER = os.getenv("API_PROVIDER", "claude").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY", "").strip()

OPENAI_MODEL = (os.getenv("OPENAI_MODEL") or "gpt-5.2").strip() or "gpt-5.2"
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com").strip() or "https://api.openai.com"
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60") or "60")

SUMMARY_MAX_TOKENS = int((os.getenv("SUMMARY_MAX_TOKENS", "800") or "800").strip() or "800")

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-4-6").strip() or "claude-opus-4-6"
ANTHROPIC_VERSION = os.getenv("ANTHROPIC_VERSION", "2024-06-19").strip() or "2024-06-19"
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").strip() or "https://api.anthropic.com"
ANTHROPIC_TIMEOUT_SECONDS = float(os.getenv("ANTHROPIC_TIMEOUT_SECONDS", "60") or "60")

WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto").strip() or "auto"
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "default").strip() or "default"
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "id").strip() or "id"


_TEMP_FILES_TO_CLEANUP: list[str] = []


def _register_temp_file(path: str) -> None:
    _TEMP_FILES_TO_CLEANUP.append(path)


def _cleanup_temp_files() -> None:
    for path in _TEMP_FILES_TO_CLEANUP:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


atexit.register(_cleanup_temp_files)


def format_timestamp(seconds: float) -> str:
    try:
        total_ms = int(round(float(seconds) * 1000.0))
    except Exception:
        total_ms = 0
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"
    return f"{minutes:02d}:{secs:02d}.{ms:03d}"

def log_message(message):
    """Log message with timestamp."""
    # Example: [2026-02-08 09:12:34.567] message
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] {message}", flush=True)


class TeeStream:
    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary

    def write(self, data):
        try:
            self.primary.write(data)
        except Exception:
            pass
        try:
            self.secondary.write(data)
        except Exception:
            pass

    def flush(self):
        try:
            self.primary.flush()
        except Exception:
            pass
        try:
            self.secondary.flush()
        except Exception:
            pass


def setup_run_log_file(log_dir: str, run_name: str) -> str:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_name}.log")
    log_file = open(log_path, "a", encoding="utf-8")

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_file)  # type: ignore[assignment]
    sys.stderr = TeeStream(original_stderr, log_file)  # type: ignore[assignment]

    def _cleanup():
        try:
            sys.stdout = original_stdout  # type: ignore[assignment]
            sys.stderr = original_stderr  # type: ignore[assignment]
        except Exception:
            pass
        try:
            log_file.flush()
            log_file.close()
        except Exception:
            pass

    atexit.register(_cleanup)
    return log_path


def require_command(command_name: str, install_hint: str) -> None:
    """Fail fast if an external command is missing."""
    if shutil.which(command_name) is None:
        log_message(f"❌ Error: Perintah '{command_name}' tidak ditemukan di PATH.")
        log_message(f"💡 Hint: {install_hint}")
        sys.exit(1)


def clip_audio_first_seconds(input_audio_path: str, seconds: float, output_stem: str) -> str:
    """Ambil hanya N detik pertama dari audio (menggunakan ffmpeg) untuk mempercepat proses."""
    try:
        seconds_f = float(seconds)
    except Exception:
        seconds_f = 0.0
    if seconds_f <= 0:
        return input_audio_path

    require_command("ffmpeg", "Install: `brew install ffmpeg`")

    safe_secs = int(seconds_f)
    out_path = os.path.join(tempfile.gettempdir(), f"{output_stem}_first{safe_secs}s.mp3")
    _register_temp_file(out_path)

    if os.path.exists(out_path):
        log_message(f"⏱️  Menggunakan clip yang sudah ada: {out_path}")
        return out_path

    log_message(f"⏱️  Agar cepat: ambil {safe_secs} detik pertama dari audio...")

    # Fast path: stream copy (lebih cepat, tapi bisa gagal pada beberapa format)
    cmd_copy = ["ffmpeg", "-y", "-i", input_audio_path, "-t", str(seconds_f), "-c", "copy", out_path]
    try:
        subprocess.run(cmd_copy, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path
    except Exception:
        pass

    # Fallback: re-encode ke mp3 (lebih kompatibel)
    cmd_reencode = [
        "ffmpeg",
        "-y",
        "-i",
        input_audio_path,
        "-t",
        str(seconds_f),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-q:a",
        "4",
        out_path,
    ]
    subprocess.run(cmd_reencode, check=True)
    return out_path


def validate_ai_provider_config(mode: str) -> None:
    """Validate API provider + key only when summary is requested."""
    if mode != "full":
        return

    if API_PROVIDER not in {"claude", "openai"}:
        log_message("❌ Error: API_PROVIDER tidak dikenali. Gunakan 'openai' atau 'claude' di .env")
        sys.exit(1)

    if API_PROVIDER == "openai" and not OPENAI_API_KEY:
        log_message("❌ Error: OPENAI_API_KEY kosong / tidak ditemukan di .env")
        sys.exit(1)

    if API_PROVIDER == "claude" and not CLAUDE_API_KEY:
        log_message("❌ Error: CLAUDE_API_KEY kosong / tidak ditemukan di .env")
        sys.exit(1)


def validate_faster_whisper_available() -> None:
    """Fail fast with a helpful message if faster-whisper isn't installed."""
    if WhisperModel is None:
        log_message("❌ Error: Paket 'faster-whisper' tidak terpasang atau gagal diimport.")
        log_message("💡 Hint: install via `pip install faster-whisper` (pastikan venv aktif)")
        sys.exit(1)


def _whisper_environment_hint() -> str:
    cuda_devices = "unknown"
    try:
        import ctranslate2  # type: ignore

        try:
            cuda_devices = str(ctranslate2.get_cuda_device_count())
        except Exception:
            cuda_devices = "unknown"
    except Exception:
        cuda_devices = "not-installed"
    return (
        f"WHISPER_DEVICE={WHISPER_DEVICE}, WHISPER_COMPUTE_TYPE={WHISPER_COMPUTE_TYPE}, "
        f"WHISPER_LANGUAGE={WHISPER_LANGUAGE}, ctranslate2_cuda_devices={cuda_devices}"
    )


@lru_cache(maxsize=4)
def get_whisper_model(model_size: str):
    """Load Whisper model once (cached) and provide actionable errors on failure."""
    validate_faster_whisper_available()
    try:
        # Faster-Whisper accepts sizes like: tiny/base/small/medium/large-v3 or a local path.
        return WhisperModel(model_size, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)  # type: ignore[misc]
    except Exception as e:
        log_message("❌ Error: gagal load WhisperModel.")
        log_message(f"   model={model_size}")
        log_message(f"   env: {_whisper_environment_hint()}")
        log_message(f"   detail: {type(e).__name__}: {e}")
        log_message("💡 Tips cepat:")
        log_message("   - Coba model lebih kecil: `-m tiny` atau `-m small`")
        log_message("   - Pastikan koneksi internet (pertama kali download model)")
        log_message("   - Jika di Mac tanpa GPU CUDA, gunakan `WHISPER_DEVICE=cpu` (opsional)")
        log_message("   - Jika error compute type, coba `WHISPER_COMPUTE_TYPE=int8` (opsional)")
        sys.exit(1)

def extract_audio(video_file, output_mp3):
    """ Ekstrak MP3 dari video menggunakan FFmpeg """
    if not os.path.exists(video_file):
        log_message(f"❌ Error: File '{video_file}' tidak ditemukan.")
        sys.exit(1)

    if os.path.exists(output_mp3):
        log_message(f"💡 File '{output_mp3}' sudah ada, melewati ekstraksi.")
        return

    command = ["ffmpeg", "-y", "-i", video_file, "-q:a", "0", "-map", "a", output_mp3]
    subprocess.run(command, check=True)

def download_file_with_ytdlp(url, output_path, overwrite=False):
    """Download file from URL using yt-dlp to specified output path."""
    output_path = os.path.splitext(output_path)[0] + ".mp3"  # Always save as .mp3

    if os.path.exists(output_path):
        if overwrite:
            os.remove(output_path)
            log_message(f"💡 File '{output_path}' dihapus karena opsi overwrite diaktifkan.")
        else:
            log_message(f"💡 File '{output_path}' sudah ada, melewati unduhan.")
            return output_path

    command = ["yt-dlp", "-x", "--audio-format", "mp3", "-o", output_path, url]
    subprocess.run(command, check=True)
    log_message(f"✅ Unduhan selesai: {output_path}")
    return output_path

def transcribe_audio(
    mp3_file,
    model_size="small",
    overwrite=False,
    output_dir=None,
    output_stem=None,
    include_timestamps: bool = False,
    vad_filter: bool = False,
    beam_size: int | None = None,
    patience: float | None = None,
    temperature: float | None = None,
):
    """Transkripsi audio menggunakan Faster-Whisper."""
    # Preflight: ensure model can be loaded (cached)
    model = get_whisper_model(model_size)
    if not os.path.exists(mp3_file):
        log_message(f"❌ Error: File '{mp3_file}' tidak ditemukan.")
        sys.exit(1)

    if output_dir is None:
        output_dir = os.path.dirname(mp3_file)
    if output_stem is None:
        output_stem = os.path.splitext(os.path.basename(mp3_file))[0]

    os.makedirs(output_dir, exist_ok=True)

    suffix = "_ts" if include_timestamps else ""
    transcript_file = os.path.join(output_dir, f"transcript_{output_stem}{suffix}.txt")
    if os.path.exists(transcript_file) and not overwrite:
        log_message(f"💡 File '{transcript_file}' sudah ada, menggunakan transkrip yang ada.")
        with open(transcript_file, 'r', encoding="utf-8", errors="replace") as file:
            return file.read()
    elif os.path.exists(transcript_file) and overwrite:
        os.remove(transcript_file)
        log_message(f"💡 File '{transcript_file}' dihapus karena opsi overwrite diaktifkan.")

    language_arg = WHISPER_LANGUAGE
    if not language_arg or str(language_arg).strip().lower() == "auto":
        language_arg = None  # type: ignore[assignment]

    transcribe_kwargs: dict = {}
    if beam_size is not None:
        transcribe_kwargs["beam_size"] = int(beam_size)
    if patience is not None:
        transcribe_kwargs["patience"] = float(patience)
    if temperature is not None:
        transcribe_kwargs["temperature"] = float(temperature)

    segments, _ = model.transcribe(
        mp3_file,
        language=language_arg,
        vad_filter=vad_filter,
        **transcribe_kwargs,
    )
    segments_list = list(segments)

    if include_timestamps:
        transcript = "\n".join(
            [f"[{format_timestamp(getattr(seg, 'start', 0.0))}] {str(getattr(seg, 'text', '')).strip()}" for seg in segments_list]
        ).strip()
    else:
        transcript = "\n".join([str(getattr(seg, "text", "")).strip() for seg in segments_list]).strip()
    log_message(f"📁 Transkrip berhasil dibuat. Menyimpan ke file: {transcript_file}")
    with open(transcript_file, 'w', encoding="utf-8") as file:
        file.write(transcript)

    return transcript


def write_transcript_text(text, output_dir, output_stem, overwrite=False):
    """Simpan teks transkrip apa adanya ke output_dir/transcript_<stem>.txt."""
    os.makedirs(output_dir, exist_ok=True)
    transcript_file = os.path.join(output_dir, f"transcript_{output_stem}.txt")

    if os.path.exists(transcript_file) and not overwrite:
        log_message(f"💡 File '{transcript_file}' sudah ada, melewati penulisan transkrip.")
        return transcript_file
    if os.path.exists(transcript_file) and overwrite:
        os.remove(transcript_file)
        log_message(f"💡 File '{transcript_file}' dihapus karena opsi overwrite diaktifkan.")

    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write(text)
    log_message(f"📁 Transkrip disimpan ke file: {transcript_file}")
    return transcript_file


def write_speaker_transcript_text(text, output_dir, output_stem, overwrite=False):
    """Simpan transkrip berlabel pembicara ke output_dir/transcript_<stem>_speaker.txt."""
    os.makedirs(output_dir, exist_ok=True)
    speaker_file = os.path.join(output_dir, f"transcript_{output_stem}_speaker.txt")

    if os.path.exists(speaker_file) and not overwrite:
        log_message(f"💡 File '{speaker_file}' sudah ada, melewati penulisan speaker transcript.")
        return speaker_file
    if os.path.exists(speaker_file) and overwrite:
        os.remove(speaker_file)
        log_message(f"💡 File '{speaker_file}' dihapus karena opsi overwrite diaktifkan.")

    with open(speaker_file, "w", encoding="utf-8") as f:
        f.write(text)
    log_message(f"📁 Speaker transcript disimpan ke file: {speaker_file}")
    return speaker_file


def _expected_output_files(
    *,
    output_dir: str,
    output_stem: str,
    include_timestamps: bool,
    diarize: bool,
    mode: str,
) -> list[str]:
    files: list[str] = []
    if diarize:
        files.append(os.path.join(output_dir, f"transcript_{output_stem}.txt"))
        files.append(os.path.join(output_dir, f"transcript_{output_stem}_speaker.txt"))
    else:
        suffix = "_ts" if include_timestamps else ""
        files.append(os.path.join(output_dir, f"transcript_{output_stem}{suffix}.txt"))

    if mode == "full":
        provider_tag = (API_PROVIDER or "ai").strip().lower()
        provider_tag = "".join([c if (c.isalnum() or c in {"-", "_"}) else "_" for c in provider_tag])
        files.append(os.path.join(output_dir, f"summary_{output_stem}_{provider_tag}.txt"))
    return files


## Speaker diarization implementation moved to transkrip_diarize.py (optional module)

def generate_summary(text, summary_type, output_dir, output_stem, overwrite=False):
    """ Pilih API berdasarkan konfigurasi di .env """
    os.makedirs(output_dir, exist_ok=True)
    provider_tag = (API_PROVIDER or "ai").strip().lower()
    provider_tag = "".join([c if (c.isalnum() or c in {"-", "_"}) else "_" for c in provider_tag])
    summary_file = os.path.join(output_dir, f"summary_{output_stem}_{provider_tag}.txt")

    if os.path.exists(summary_file) and not overwrite:
        log_message(f"💡 File '{summary_file}' sudah ada, menggunakan ringkasan yang ada.")
        with open(summary_file, "r", encoding="utf-8") as file:
            return file.read()

    if os.path.exists(summary_file) and overwrite:
        os.remove(summary_file)
        log_message(f"💡 File '{summary_file}' dihapus karena opsi overwrite diaktifkan.")

    log_message(f"🔄 Mulai pembuatan ringkasan dengan {API_PROVIDER} API...")

    if API_PROVIDER == "claude":
        summary = summarize_with_claude(text, summary_type)
    elif API_PROVIDER == "openai":
        summary = summarize_with_openai(text, summary_type)
    else:
        error_message = "Error: API Provider tidak dikenali. Pilih 'openai' atau 'claude' di .env."
        log_message(error_message)
        return error_message

    # Ensure summary is a string
    if isinstance(summary, list) and summary:
        # Anthropic returns list of blocks: [{"type":"text","text":"..."}, ...]
        first = summary[0]
        if isinstance(first, dict):
            summary = first.get("text") or first.get("content") or "Error: Ringkasan tidak ditemukan."
        else:
            summary = str(first)
    elif isinstance(summary, dict):
        summary = summary.get("text") or summary.get("content") or str(summary)
        
    summary_str = str(summary)

    log_message(f"📁 Ringkasan berhasil dibuat. Menyimpan ke file: {summary_file}")
    with open(summary_file, 'w', encoding="utf-8") as file:
        file.write(summary_str)

    return summary_str

def _extract_anthropic_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        text = "\n".join([p for p in parts if p]).strip()
        return text
    if isinstance(content, dict):
        return content.get("text") or content.get("content") or str(content)
    return str(content)


def _build_meeting_minutes_prompt(text: str, summary_type: str):
    st = (summary_type or "singkat").strip().lower()

    if st in {"aksi", "action", "tindak lanjut", "tindaklanjut"}:
        focus = (
            "Fokus utama: action items / tindak lanjut. Jika ada, sertakan keputusan yang sudah final. "
            "Lewati bagian lain bila tidak relevan."
        )
    elif st in {"poin", "bullet", "bullets"}:
        focus = "Fokus utama: ringkasan berbentuk poin-poin singkat yang mudah dibaca."
    elif st in {"detail", "lengkap", "notulen", "notula", "minutes"}:
        focus = "Fokus utama: notulen rapat yang detail dan rapi."
    else:
        focus = "Fokus utama: notulen rapat ringkas (ringkasan eksekutif + keputusan + aksi)."

    system = (
        "Kamu adalah notulis rapat profesional. Tugasmu membuat NOTULEN dari transkrip yang diberikan. "
        "Tulis dalam Bahasa Indonesia yang rapi dan formal, tanpa mengarang detail yang tidak ada di transkrip. "
        "Jika informasi seperti PIC/tanggal tidak disebutkan, tulis '-' atau 'Belum disebut'. "
        "Gunakan format Markdown. "
        "Jika transkrip punya timestamp seperti [00:12.345], boleh rujuk timestamp itu untuk poin penting. "
        f"{focus}"
    )

    template = (
        "Buat notulen dengan struktur berikut (jaga urutan):\n"
        "1) Ringkasan Eksekutif (3-7 bullet)\n"
        "2) Agenda/Topik yang Dibahas (bullet)\n"
        "3) Keputusan (bullet; jika tidak ada tulis 'Tidak ada keputusan final')\n"
        "4) Action Items (tabel: Aksi | PIC | Deadline | Catatan)\n"
        "5) Isu/Risiko/Blocker (bullet)\n"
        "6) Pertanyaan Terbuka (bullet)\n"
        "7) Catatan Penting / Kutipan (opsional, boleh sertakan timestamp)\n"
        "\n"
        "Transkrip:\n"
        f"{text}"
    )

    return system, template

def summarize_with_claude(text, summary_type):
    """ Menggunakan Claude AI untuk ringkasan """
    if not CLAUDE_API_KEY:
        return "Error: API Key Claude tidak ditemukan."

    system_prompt, user_prompt = _build_meeting_minutes_prompt(text, summary_type)

    headers = {
        "x-api-key": CLAUDE_API_KEY,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json"
    }
    data = {
        "model": CLAUDE_MODEL,
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": SUMMARY_MAX_TOKENS,
        "temperature": 0.2,
    }
    
    response = requests.post(
        f"{ANTHROPIC_BASE_URL.rstrip('/')}/v1/messages",
        json=data,
        headers=headers,
        timeout=ANTHROPIC_TIMEOUT_SECONDS,
    )
    if response.status_code == 200:
        payload = response.json()
        content = payload.get("content")
        extracted = _extract_anthropic_text(content)
        return extracted or "Ringkasan tidak ditemukan."
    else:
        return f"Error Claude AI: {response.text}"

def summarize_with_openai(text, summary_type):
    """ Menggunakan OpenAI GPT untuk ringkasan """
    if not OPENAI_API_KEY:
        return "Error: API Key OpenAI tidak ditemukan."

    system_prompt, user_prompt = _build_meeting_minutes_prompt(text, summary_type)

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    model = OPENAI_MODEL

    def _extract_openai_text(payload: dict) -> str:
        # Chat Completions typical shape: choices[0].message.content
        try:
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                choice0 = choices[0] if isinstance(choices[0], dict) else None
                if isinstance(choice0, dict):
                    msg = choice0.get("message")
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        if isinstance(content, str):
                            return content
                        if isinstance(content, list):
                            parts: list[str] = []
                            for part in content:
                                if isinstance(part, str):
                                    parts.append(part)
                                elif isinstance(part, dict):
                                    t = part.get("text") or part.get("content")
                                    if isinstance(t, str) and t:
                                        parts.append(t)
                            joined = "\n".join([p for p in parts if p]).strip()
                            if joined:
                                return joined
                    # Some variants might use 'text' at choice level
                    t2 = choice0.get("text")
                    if isinstance(t2, str) and t2.strip():
                        return t2.strip()
        except Exception:
            pass

        # Fallbacks (defensive)
        for k in ("output_text", "text", "content"):
            v = payload.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    # GPT-5 family uses max_completion_tokens; others usually accept max_tokens
    if model.lower().startswith("gpt-5"):
        data["max_completion_tokens"] = SUMMARY_MAX_TOKENS
    else:
        data["max_tokens"] = SUMMARY_MAX_TOKENS

    response = requests.post(
        f"{OPENAI_BASE_URL.rstrip('/')}/v1/chat/completions",
        json=data,
        headers=headers,
        timeout=OPENAI_TIMEOUT_SECONDS,
    )
    if response.status_code == 200:
        try:
            payload = response.json()
        except Exception as e:
            return f"Error OpenAI: gagal parse JSON response ({type(e).__name__}: {e}). Raw: {response.text[:2000]}"

        extracted = _extract_openai_text(payload)
        if extracted.strip():
            return extracted

        # Avoid writing empty summary files.
        try:
            import json as _json  # local import

            raw = _json.dumps(payload, ensure_ascii=False)
        except Exception:
            raw = str(payload)
        return (
            "Error OpenAI: response 200 tapi konten ringkasan kosong. "
            "Coba naikkan SUMMARY_MAX_TOKENS, atau jalankan lagi. "
            f"Raw response (truncated): {raw[:2000]}"
        )
    else:
        return f"Error OpenAI: {response.text}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transkrip dan ringkasan media (video/audio/url/text).")
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="(Opsional) Hanya download/cache model Whisper (-m/--model) lalu keluar. Tidak perlu -f/-u/--text.",
    )
    parser.add_argument("-f", "--file", help="Lokasi file (video/audio/text)")
    parser.add_argument("-u", "--url", help="Sumber URL (video/audio)")
    parser.add_argument("--text", help="Input teks mentah langsung (tanpa file)")
    parser.add_argument("--input-type", choices=["video", "audio", "url", "text"], default=None,
                        help="Tipe input: video, audio, url, atau text (jika tidak diset akan dideteksi dari file)")
    parser.add_argument("-m", "--model", default="small", help="Model Whisper yang digunakan (default: small)")
    parser.add_argument("--output-dir", default="output",
                        help="Folder output untuk transkrip/ringkasan (default: ./output)")
    parser.add_argument("--log-dir", default="log",
                        help="Folder log proses (default: ./log)")
    parser.add_argument("--diarize", action="store_true",
                        help="(Opsional) Tandai pembicara (speaker diarization) untuk audio/video/URL")
    parser.add_argument("--min-speakers", type=int, default=None,
                        help="(Opsional) Perkiraan minimum jumlah pembicara")
    parser.add_argument("--max-speakers", type=int, default=None,
                        help="(Opsional) Perkiraan maksimum jumlah pembicara")
    parser.add_argument("--unsafe-torch-load", action="store_true",
                        help="(Opsional) Workaround PyTorch 2.6+: paksa torch.load(weights_only=False) untuk diarization (gunakan hanya jika percaya sumber model)")
    parser.add_argument("--first-minutes", type=float, default=None,
                        help="(Opsional) Agar cepat: ambil hanya N menit pertama dari audio sebelum transkripsi/diarize. Contoh: --first-minutes 10")
    parser.add_argument("--first-seconds", type=float, default=None,
                        help="(Opsional) Versi detik dari --first-minutes. Contoh: --first-seconds 600")
    parser.add_argument(
        "--mode",
        choices=["transcribe", "full", "transkrip", "lengkap"],
        default="full",
        help="Mode kerja: 'transkrip'/'transcribe' hanya transkrip, 'lengkap'/'full' termasuk ringkasan",
    )
    parser.add_argument("-t", "--tipe", default="singkat", help="Gaya ringkasan (mis: singkat, detail, poin, notulen) (default: singkat)")
    parser.add_argument("-o", "--overwrite", action="store_true",
                        help="Hapus file transkrip dan ringkasan sebelumnya jika sudah ada")
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="(Opsional) Sertakan timestamp per segmen untuk output transkrip (faster-whisper). File akan bernama transcript_<stem>_ts.txt",
    )
    parser.add_argument(
        "--quality",
        choices=["fast", "balanced", "best"],
        default="best",
        help=(
            "Preset kualitas decoding. 'best' lebih akurat (lebih lambat) dan menjadi default, 'fast' lebih cepat, 'balanced' di tengah. "
            "Catatan: preset bisa mengubah default beam/VAD dan (jika -m/--model tidak diset) dapat menaikkan model default small -> medium."
        ),
    )
    parser.add_argument(
        "--vad-filter",
        action="store_true",
        help="(Opsional) Aktifkan VAD filter pada faster-whisper untuk mengurangi halusinasi saat banyak diam/senyap.",
    )
    parser.add_argument(
        "--no-vad-filter",
        action="store_true",
        help="(Opsional) Paksa matikan VAD filter (berguna jika preset --quality mengaktifkan VAD).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="(Opsional) Beam size untuk decoding (lebih besar biasanya lebih akurat tapi lebih lambat). Contoh: --beam-size 10",
    )
    parser.add_argument(
        "--patience",
        type=float,
        default=None,
        help="(Opsional) Patience untuk beam search. Contoh: --patience 1.2",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="(Opsional) Temperature decoding. Untuk kualitas stabil biasanya 0.0. Contoh: --temperature 0.0",
    )
    parser.add_argument(
        "--print-results",
        action="store_true",
        help="(Opsional) Cetak hasil transkrip dan ringkasan ke console. Default: tidak dicetak (hanya disimpan ke file).",
    )

    args = parser.parse_args()

    # Validasi argumen
    if args.prefetch:
        # Setup logging early for consistent output
        output_dir = args.output_dir
        log_dir = args.log_dir
        if not os.path.isabs(log_dir):
            log_dir = os.path.abspath(os.path.join(os.getcwd(), log_dir))
        run_name = datetime.now().strftime("prefetch_%Y%m%d_%H%M%S")
        log_path = setup_run_log_file(log_dir, run_name)
        log_message(f"📝 Log file: {log_path}")

        user_specified_model = ("-m" in sys.argv) or ("--model" in sys.argv)
        whisper_model = args.model
        if args.quality == "best" and (not user_specified_model) and args.model == "small":
            whisper_model = "medium"
        validate_faster_whisper_available()
        log_message(f"⬇️  Prefetch model Whisper: {whisper_model}")
        try:
            get_whisper_model(whisper_model)
        except KeyboardInterrupt:
            log_message("⏹️  Prefetch dibatalkan. Download parsial (jika ada) biasanya tersimpan di cache dan bisa lanjut saat dijalankan lagi.")
            raise SystemExit(130)
        log_message("✅ Prefetch selesai (model sudah ada di cache).")
        raise SystemExit(0)

    if args.url and args.file:
        log_message("❌ Error: Argumen -u/--url dan -f/--file tidak boleh digunakan bersamaan.")
        sys.exit(1)

    if args.text and (args.url or args.file):
        log_message("❌ Error: Argumen --text tidak boleh digabung dengan -u/--url atau -f/--file.")
        sys.exit(1)

    if not args.file and not args.url and not args.text:
        log_message("❌ Error: Salah satu dari argumen -f/--file atau -u/--url harus disertakan.")
        sys.exit(1)

    input_path = args.file
    whisper_model = args.model
    summary_type = args.tipe.lower()
    overwrite = args.overwrite
    include_timestamps = args.timestamps
    vad_filter = args.vad_filter
    no_vad_filter = args.no_vad_filter
    quality = args.quality
    beam_size = args.beam_size
    patience = args.patience
    temperature = args.temperature
    mode = args.mode
    input_type = args.input_type
    output_dir = args.output_dir
    log_dir = args.log_dir
    diarize = args.diarize
    min_speakers = args.min_speakers
    max_speakers = args.max_speakers
    unsafe_torch_load = args.unsafe_torch_load
    first_minutes = args.first_minutes
    first_seconds = args.first_seconds
    print_results = args.print_results

    if first_minutes is not None and first_seconds is not None:
        log_message("❌ Error: Gunakan salah satu: --first-minutes ATAU --first-seconds (jangan dua-duanya).")
        sys.exit(1)

    clip_seconds = None
    if first_seconds is not None:
        clip_seconds = float(first_seconds)
    elif first_minutes is not None:
        clip_seconds = float(first_minutes) * 60.0

    if not os.path.isabs(output_dir):
        output_dir = os.path.abspath(os.path.join(os.getcwd(), output_dir))

    if not os.path.isabs(log_dir):
        log_dir = os.path.abspath(os.path.join(os.getcwd(), log_dir))

    # Quality presets (aim: better accuracy by default when requested)
    # Only apply defaults when user did not explicitly set the related knobs.
    user_specified_model = ("-m" in sys.argv) or ("--model" in sys.argv)
    if quality == "best":
        if (not user_specified_model) and args.model == "small":
            whisper_model = "medium"
        if not vad_filter and not no_vad_filter:
            vad_filter = True
        if beam_size is None:
            beam_size = 10
        if patience is None:
            patience = 1.2
        if temperature is None:
            temperature = 0.0
    elif quality == "fast":
        if beam_size is None:
            beam_size = 1
        if temperature is None:
            temperature = 0.0

    if no_vad_filter:
        vad_filter = False

    run_name = datetime.now().strftime("transkrip_%Y%m%d_%H%M%S")
    log_path = setup_run_log_file(log_dir, run_name)
    log_message(f"📝 Log file: {log_path}")

    try:
        diarize_fn = None
        if diarize:
            try:
                from transkrip_diarize import diarize_with_whisperx as diarize_fn  # type: ignore
            except Exception as e:
                log_message("❌ Error: fitur --diarize membutuhkan modul tambahan.")
                log_message("💡 Install: `pip install -r requirements-diarize.txt`")
                log_message(f"   detail: {type(e).__name__}: {e}")
                sys.exit(1)

        # Normalize mode aliases
        if mode == "transkrip":
            mode = "transcribe"
        elif mode == "lengkap":
            mode = "full"

        # Determine input type if not provided
        if input_type is None:
            if args.url:
                input_type = "url"
            elif args.text:
                input_type = "text"
            else:
                _, ext = os.path.splitext(input_path or "")
                ext = ext.lower()
                if ext in [".mp4", ".mkv", ".mov", ".avi"]:
                    input_type = "video"
                elif ext in [".mp3", ".wav", ".m4a", ".aac", ".flac"]:
                    input_type = "audio"
                elif ext in [".txt"]:
                    input_type = "text"
                else:
                    input_type = "video"

        # Auto-check: only enforce AI config if summary is requested
        validate_ai_provider_config(mode)

        transcript = None
        output_stem = "output"

        if input_type == "url":
            validate_faster_whisper_available()
            # Preflight load to fail fast before downloading
            get_whisper_model(whisper_model)
            require_command("yt-dlp", "Install: `pip install yt-dlp` (atau `brew install yt-dlp`)")
            temp_dir = tempfile.gettempdir()
            temp_name = os.path.basename(args.url.split("?")[0])
            download_target = os.path.join(temp_dir, temp_name)
            log_message("🔄 Mengunduh sumber dari URL...")
            downloaded = download_file_with_ytdlp(args.url, download_target, overwrite)
            output_mp3 = downloaded
            output_stem = os.path.splitext(os.path.basename(output_mp3))[0]
            if clip_seconds and clip_seconds > 0:
                output_mp3 = clip_audio_first_seconds(output_mp3, clip_seconds, output_stem)
                output_stem = f"{output_stem}_first{int(clip_seconds)}s"
            if diarize:
                log_message("🔄 Transkripsi + diarization (speaker) dimulai...")
                if diarize_fn is None:
                    raise RuntimeError("diarize_fn is not available")
                plain_text, speaker_text = diarize_fn(
                    output_mp3,
                    whisper_model,
                    min_speakers,
                    max_speakers,
                    unsafe_torch_load,
                    beam_size,
                    patience,
                    temperature,
                    log_message=log_message,
                    format_timestamp=format_timestamp,
                    whisper_device=WHISPER_DEVICE,
                    whisper_compute_type=WHISPER_COMPUTE_TYPE,
                    whisper_language=WHISPER_LANGUAGE,
                )
                write_transcript_text(plain_text, output_dir, output_stem, overwrite)
                write_speaker_transcript_text(speaker_text, output_dir, output_stem, overwrite)
                transcript = speaker_text
                log_message("✅ Transkripsi + diarization selesai.")
            else:
                log_message("🔄 Transkripsi audio dimulai...")
                transcript = transcribe_audio(
                    output_mp3,
                    whisper_model,
                    overwrite,
                    output_dir=output_dir,
                    output_stem=output_stem,
                    include_timestamps=include_timestamps,
                    vad_filter=vad_filter,
                    beam_size=beam_size,
                    patience=patience,
                    temperature=temperature,
                )
                log_message("✅ Transkripsi selesai.")

        elif input_type == "video":
            validate_faster_whisper_available()
            get_whisper_model(whisper_model)
            require_command("ffmpeg", "Install: `brew install ffmpeg`")
            video_file = input_path
            if not video_file or not os.path.exists(video_file):
                log_message("❌ Error: File video tidak ditemukan.")
                sys.exit(1)
            output_mp3 = os.path.splitext(video_file)[0] + ".mp3"
            if not video_file.endswith(".mp3"):
                log_message("🔄 Ekstraksi audio dimulai...")
                extract_audio(video_file, output_mp3)
                log_message("✅ Ekstraksi audio selesai.")
            else:
                output_mp3 = video_file
            output_stem = os.path.splitext(os.path.basename(output_mp3))[0]
            if clip_seconds and clip_seconds > 0:
                output_mp3 = clip_audio_first_seconds(output_mp3, clip_seconds, output_stem)
                output_stem = f"{output_stem}_first{int(clip_seconds)}s"
            if diarize:
                log_message("🔄 Transkripsi + diarization (speaker) dimulai...")
                if diarize_fn is None:
                    raise RuntimeError("diarize_fn is not available")
                plain_text, speaker_text = diarize_fn(
                    output_mp3,
                    whisper_model,
                    min_speakers,
                    max_speakers,
                    unsafe_torch_load,
                    beam_size,
                    patience,
                    temperature,
                    log_message=log_message,
                    format_timestamp=format_timestamp,
                    whisper_device=WHISPER_DEVICE,
                    whisper_compute_type=WHISPER_COMPUTE_TYPE,
                    whisper_language=WHISPER_LANGUAGE,
                )
                write_transcript_text(plain_text, output_dir, output_stem, overwrite)
                write_speaker_transcript_text(speaker_text, output_dir, output_stem, overwrite)
                transcript = speaker_text
                log_message("✅ Transkripsi + diarization selesai.")
            else:
                log_message("🔄 Transkripsi audio dimulai...")
                transcript = transcribe_audio(
                    output_mp3,
                    whisper_model,
                    overwrite,
                    output_dir=output_dir,
                    output_stem=output_stem,
                    include_timestamps=include_timestamps,
                    vad_filter=vad_filter,
                    beam_size=beam_size,
                    patience=patience,
                    temperature=temperature,
                )
                log_message("✅ Transkripsi selesai.")

        elif input_type == "audio":
            validate_faster_whisper_available()
            get_whisper_model(whisper_model)
            audio_file = input_path
            if not audio_file or not os.path.exists(audio_file):
                log_message("❌ Error: File audio tidak ditemukan.")
                sys.exit(1)
            output_stem = os.path.splitext(os.path.basename(audio_file))[0]
            if clip_seconds and clip_seconds > 0:
                audio_file = clip_audio_first_seconds(audio_file, clip_seconds, output_stem)
                output_stem = f"{output_stem}_first{int(clip_seconds)}s"
            if diarize:
                log_message("🔄 Transkripsi + diarization (speaker) dimulai...")
                if diarize_fn is None:
                    raise RuntimeError("diarize_fn is not available")
                plain_text, speaker_text = diarize_fn(
                    audio_file,
                    whisper_model,
                    min_speakers,
                    max_speakers,
                    unsafe_torch_load,
                    beam_size,
                    patience,
                    temperature,
                    log_message=log_message,
                    format_timestamp=format_timestamp,
                    whisper_device=WHISPER_DEVICE,
                    whisper_compute_type=WHISPER_COMPUTE_TYPE,
                    whisper_language=WHISPER_LANGUAGE,
                )
                write_transcript_text(plain_text, output_dir, output_stem, overwrite)
                write_speaker_transcript_text(speaker_text, output_dir, output_stem, overwrite)
                transcript = speaker_text
                log_message("✅ Transkripsi + diarization selesai.")
            else:
                transcript = transcribe_audio(
                    audio_file,
                    whisper_model,
                    overwrite,
                    output_dir=output_dir,
                    output_stem=output_stem,
                    include_timestamps=include_timestamps,
                    vad_filter=vad_filter,
                    beam_size=beam_size,
                    patience=patience,
                    temperature=temperature,
                )

        elif input_type == "text":
            if diarize:
                log_message("❌ Error: --diarize tidak berlaku untuk input text.")
                sys.exit(1)
            if args.text:
                transcript = args.text
                output_stem = datetime.now().strftime("text_%Y%m%d_%H%M%S")
            else:
                text_file = input_path
                if not text_file or not os.path.exists(text_file):
                    log_message("❌ Error: File teks tidak ditemukan.")
                    sys.exit(1)
                with open(text_file, "r", encoding="utf-8", errors="replace") as f:
                    transcript = f.read()
                output_stem = os.path.splitext(os.path.basename(text_file))[0]

            # Untuk input text, tidak ada proses transkripsi ulang.
            # Simpan teks input sebagai "transkrip" agar output konsisten.
            write_transcript_text(transcript, output_dir, output_stem, overwrite)

        else:
            log_message(f"❌ Error: Tipe input tidak didukung: {input_type}")
            sys.exit(1)

        if mode == "full":
            # Buat ringkasan dengan AI
            log_message("🔄 Pembuatan ringkasan dimulai...")
            summary = generate_summary(transcript, summary_type, output_dir, output_stem, overwrite)
            log_message("✅ Pembuatan ringkasan selesai.")
        else:
            summary = "(skipped - transcribe only mode)"

        # Default: jangan spam console dengan hasil panjang.
        # Tetap log file-path agar mudah ditemukan.
        expected_files = _expected_output_files(
            output_dir=output_dir,
            output_stem=output_stem,
            include_timestamps=include_timestamps,
            diarize=diarize,
            mode=mode,
        )
        log_message("📦 Output files:")
        for p in expected_files:
            log_message(f"   - {p}")

        if print_results:
            print(f"\n📜 TRANSCRIPT\n\n{transcript}\n")
            if mode == "full":
                print(f"\n📜 RINGKASAN ({summary_type.upper()})\n\n{summary}\n")
    except Exception as e:
        log_message(f"❌ Error: {e}")

# Run the script
# python3 transkrip.py -f "/Users/thesuhu/Downloads/Temp/output.mp4" -m small -t detail
# python3 transkrip.py -u "https://example.com/video.mp4" -m small -t detail