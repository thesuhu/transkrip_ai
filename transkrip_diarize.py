"""WhisperX + PyAnnote speaker diarization (optional module).

This file is intentionally separated so the core transcription workflow can run
without installing heavy diarization dependencies.

Install diarization deps:
  pip install -r requirements-diarize.txt
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional, Tuple


def diarize_with_whisperx(
    audio_file: str,
    model_size: str,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    unsafe_torch_load: bool = False,
    beam_size: Optional[int] = None,
    patience: Optional[float] = None,
    temperature: Optional[float] = None,
    *,
    log_message: Callable[[str], None],
    format_timestamp: Callable[[float], str],
    whisper_device: str,
    whisper_compute_type: str,
    whisper_language: str,
) -> Tuple[str, str]:
    """Transcribe + diarize via WhisperX. Returns (plain_text, speaker_text)."""

    try:
        import whisperx  # type: ignore
    except Exception as e:
        log_message("❌ Error: fitur diarization membutuhkan package 'whisperx'.")
        log_message("💡 Hint: install via `pip install -r requirements-diarize.txt` (pastikan venv aktif)")
        log_message(f"   detail: {type(e).__name__}: {e}")
        raise SystemExit(1)

    # PyTorch 2.6+ defaults torch.load(weights_only=True) which can reject some objects in
    # pyannote/whisperx checkpoints. We try allowlisting common OmegaConf classes.
    # If it still fails, user can opt-in to unsafe torch.load(weights_only=False).
    try:
        import torch  # type: ignore

        if unsafe_torch_load or (os.getenv("WHISPERX_UNSAFE_TORCH_LOAD", "").strip() == "1"):
            original_torch_load = torch.load

            def _torch_load_unsafe(*args, **kwargs):
                kwargs["weights_only"] = False
                return original_torch_load(*args, **kwargs)

            torch.load = _torch_load_unsafe  # type: ignore[assignment]
            log_message("⚠️  Unsafe mode aktif: torch.load(weights_only=False) untuk diarization.")

        add_safe = getattr(getattr(torch, "serialization", None), "add_safe_globals", None)
        if callable(add_safe):
            try:
                import typing
                import collections

                from omegaconf.listconfig import ListConfig  # type: ignore
                from omegaconf.dictconfig import DictConfig  # type: ignore
                from omegaconf.base import ContainerMetadata  # type: ignore
                try:
                    from omegaconf.base import Metadata  # type: ignore
                except Exception:
                    Metadata = None  # type: ignore
                try:
                    from omegaconf.nodes import AnyNode  # type: ignore
                except Exception:
                    AnyNode = None  # type: ignore

                safe_globals = [
                    ListConfig,
                    DictConfig,
                    ContainerMetadata,
                    typing.Any,
                    int,
                    float,
                    str,
                    bool,
                    list,
                    dict,
                    tuple,
                    set,
                    collections.defaultdict,
                    collections.OrderedDict,
                ]
                if AnyNode is not None:
                    safe_globals.append(AnyNode)
                if Metadata is not None:
                    safe_globals.append(Metadata)
                add_safe(safe_globals)
            except Exception:
                pass
    except Exception:
        pass

    device = "cpu" if whisper_device in {"auto", "cpu"} else whisper_device
    if device not in {"cpu", "cuda"}:
        device = "cpu"

    # WhisperX default may request float16; that fails on CPU in many setups.
    if whisper_compute_type in {"default", "", None}:  # type: ignore[comparison-overlap]
        compute_type = "int8" if device == "cpu" else "float16"
    else:
        compute_type = whisper_compute_type
        if device == "cpu" and compute_type in {"float16", "float16_int8", "int8_float16"}:
            log_message("⚠️  WHISPER_COMPUTE_TYPE float16 tidak cocok untuk CPU; override ke float32.")
            compute_type = "float32"

    # Token: single source of truth
    hf_token = (os.getenv("HF_TOKEN") or "").strip().strip('"').strip("'") or None
    log_message(f"🔑 HF token terdeteksi (HF_TOKEN): {'YA' if hf_token else 'TIDAK'}")
    if not hf_token:
        log_message("❌ Error: HF_TOKEN belum diset. Fitur --diarize membutuhkan token Hugging Face.")
        log_message("💡 Set di .env: HF_TOKEN=hf_... (lalu jalankan ulang)")
        raise SystemExit(1)

    os.environ["HF_TOKEN"] = hf_token

    # Preflight: surface real Hugging Face errors (e.g., gated repo 403)
    _GatedRepoError = type("GatedRepoError", (Exception,), {})
    try:
        from huggingface_hub.errors import GatedRepoError as _GatedRepoError  # type: ignore
    except Exception:
        pass

    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        try:
            from pyannote.audio.core.pipeline import PIPELINE_PARAMS_NAME  # type: ignore

            params_name = PIPELINE_PARAMS_NAME
        except Exception:
            params_name = "config.yaml"

        diar_model_id = "pyannote/speaker-diarization-3.1"

        preflight_ok = False
        config_path = None
        try:
            try:
                config_path = hf_hub_download(
                    diar_model_id,
                    params_name,
                    repo_type="model",
                    token=hf_token,  # type: ignore[call-arg]
                    local_files_only=True,
                )
            except TypeError:
                config_path = hf_hub_download(
                    diar_model_id,
                    params_name,
                    repo_type="model",
                    use_auth_token=hf_token,  # type: ignore[call-arg]
                    local_files_only=True,
                )
            preflight_ok = True
        except Exception:
            preflight_ok = False

        if not preflight_ok:
            try:
                config_path = hf_hub_download(diar_model_id, params_name, repo_type="model", token=hf_token)  # type: ignore[call-arg]
            except TypeError:
                config_path = hf_hub_download(diar_model_id, params_name, repo_type="model", use_auth_token=hf_token)  # type: ignore[call-arg]

        deps: set[str] = {diar_model_id}
        try:
            if config_path and os.path.exists(str(config_path)):
                import re

                content = Path(str(config_path)).read_text(encoding="utf-8", errors="replace")
                for m in re.findall(r"pyannote/[A-Za-z0-9_.\-]+", content):
                    deps.add(m)
        except Exception:
            pass

        for dep_id in sorted(deps):
            if not dep_id.startswith("pyannote/"):
                continue

            # Cache first
            try:
                try:
                    hf_hub_download(dep_id, "config.yaml", repo_type="model", token=hf_token, local_files_only=True)  # type: ignore[call-arg]
                    continue
                except TypeError:
                    hf_hub_download(dep_id, "config.yaml", repo_type="model", use_auth_token=hf_token, local_files_only=True)  # type: ignore[call-arg]
                    continue
            except Exception:
                pass

            # Online fallback
            try:
                try:
                    hf_hub_download(dep_id, "config.yaml", repo_type="model", token=hf_token)  # type: ignore[call-arg]
                except TypeError:
                    hf_hub_download(dep_id, "config.yaml", repo_type="model", use_auth_token=hf_token)  # type: ignore[call-arg]
            except Exception as dep_e:
                if isinstance(dep_e, _GatedRepoError):
                    log_message("❌ Error: Akses dependency model diarization masih gated/ditolak (403).")
                    log_message(f"💡 Buka dan setujui akses/terms di: https://huggingface.co/{dep_id}")
                    log_message("   Setelah itu coba ulang. Detail:")
                    log_message(f"   {dep_e}")
                    raise SystemExit(1)
    except Exception as e:
        if isinstance(e, _GatedRepoError):
            log_message("❌ Error: Akses ke model diarization masih gated/ditolak (403).")
            log_message("💡 Buka dan setujui akses/terms di: https://huggingface.co/pyannote/speaker-diarization-3.1")
            log_message("   Setelah itu coba ulang. Detail:")
            log_message(f"   {e}")
            raise SystemExit(1)

        # Let WhisperX/pyannote handle unknown HF issues.
        pass

    try:
        asr_options: dict[str, object] = {}
        if beam_size is not None:
            asr_options["beam_size"] = int(beam_size)
        if patience is not None:
            asr_options["patience"] = float(patience)
        if temperature is not None:
            # WhisperX expects `temperatures` list (not `temperature`).
            asr_options["temperatures"] = [float(temperature)]

        kwargs: dict[str, object] = {"compute_type": compute_type}
        if asr_options:
            kwargs["asr_options"] = asr_options
        model = whisperx.load_model(model_size, device=device, **kwargs)

        language_arg = whisper_language
        if not language_arg or str(language_arg).strip().lower() == "auto":
            language_arg = None
        log_message(f"🗣️  WhisperX language: {language_arg or 'auto-detect'}")

        result = model.transcribe(audio_file, language=language_arg)
    except Exception as e:
        log_message("❌ Error: WhisperX gagal melakukan transkripsi.")
        log_message(f"   detail: {type(e).__name__}: {e}")
        if type(e).__name__ in {"UnpicklingError", "PicklingError"} and not (
            unsafe_torch_load or (os.getenv("WHISPERX_UNSAFE_TORCH_LOAD", "").strip() == "1")
        ):
            log_message("💡 Ini biasanya akibat PyTorch 2.6+ (weights_only=True) yang menolak checkpoint pyannote.")
            log_message("   Solusi cepat (opt-in, hanya jika kamu percaya sumber modelnya):")
            log_message("   - Jalankan dengan flag: --unsafe-torch-load")
            log_message("   - atau set env: WHISPERX_UNSAFE_TORCH_LOAD=1")
        raise SystemExit(1)

    segments = result.get("segments") or []
    plain_text = "\n".join([(s.get("text") or "").strip() for s in segments]).strip()

    aligned = None
    try:
        language_code = result.get("language") or (language_arg or whisper_language)
        align_model, metadata = whisperx.load_align_model(language_code=language_code, device=device)
        aligned = whisperx.align(segments, align_model, metadata, audio_file, device)
    except Exception:
        aligned = {"segments": segments, "language": result.get("language") or (language_arg or whisper_language)}

    try:
        diarization_pipeline_cls = getattr(whisperx, "DiarizationPipeline", None)
        if diarization_pipeline_cls is None:
            try:
                from whisperx.diarize import DiarizationPipeline  # type: ignore

                diarization_pipeline_cls = DiarizationPipeline
            except Exception as import_err:
                raise AttributeError("DiarizationPipeline tidak ditemukan (whisperx versi ini tidak kompatibel)") from import_err

        diarize_pipeline = diarization_pipeline_cls(use_auth_token=hf_token, device=device)
    except Exception as e:
        log_message("❌ Error: gagal inisialisasi diarization pipeline.")
        log_message("💡 Biasanya butuh token Hugging Face untuk model diarization.")
        log_message("   Set env var: HF_TOKEN")
        log_message(f"   detail: {type(e).__name__}: {e}")
        raise SystemExit(1)

    try:
        diarize_kwargs = {}
        if min_speakers is not None:
            diarize_kwargs["min_speakers"] = int(min_speakers)
        if max_speakers is not None:
            diarize_kwargs["max_speakers"] = int(max_speakers)
        diarize_segments = diarize_pipeline(audio_file, **diarize_kwargs)
    except TypeError:
        diarize_segments = diarize_pipeline(audio_file)
    except Exception as e:
        log_message("❌ Error: proses diarization gagal.")
        log_message(f"   detail: {type(e).__name__}: {e}")
        raise SystemExit(1)

    try:
        assign_fn = getattr(whisperx, "assign_word_speakers", None)
        if assign_fn is None:
            raise AttributeError("whisperx.assign_word_speakers tidak tersedia (versi whisperx tidak kompatibel)")
        with_speakers = assign_fn(diarize_segments, aligned)
    except Exception as e:
        log_message("❌ Error: gagal menggabungkan hasil diarization ke transkrip.")
        log_message(f"   detail: {type(e).__name__}: {e}")
        raise SystemExit(1)

    speaker_lines = []
    for seg in (with_speakers.get("segments") or []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = seg.get("speaker") or "SPEAKER"
        start = seg.get("start", 0.0)
        speaker_lines.append(f"[{format_timestamp(float(start))}] {speaker}: {text}")

    speaker_text = "\n".join(speaker_lines).strip() or plain_text
    return plain_text, speaker_text
