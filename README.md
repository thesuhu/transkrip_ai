# Transkrip AI

CLI untuk:
- Transkrip audio/video/URL pakai Faster-Whisper
- (Opsional) Ringkas hasil transkrip pakai OpenAI atau Claude

## Prasyarat

- Python 3.10+ (disarankan pakai venv)
- `ffmpeg` (wajib untuk input video)
- `yt-dlp` (wajib untuk input URL)

Install tool OS (macOS):

```bash
brew install ffmpeg
# opsional: yt-dlp via brew
brew install yt-dlp
```

## Setup Python

Aktifkan venv (kalau belum):

```bash
python -m venv venv
source venv/bin/activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

## Konfigurasi `.env`

Workspace ini sudah punya `.env.example`. Copy jadi `.env`:

```bash
cp .env.example .env
```

Konfigurasi minimal (set `API_PROVIDER` cukup sekali):

```env
# Pilih API yang akan digunakan: openai atau claude
API_PROVIDER=claude # Pilihan: 'openai' atau 'claude'
```

Lalu isi kredensial sesuai provider yang dipilih:

### Jika `API_PROVIDER=openai`

```env
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-5.2
```

### Jika `API_PROVIDER=claude`

```env
CLAUDE_API_KEY=your_key
ANTHROPIC_VERSION=2024-06-19
CLAUDE_MODEL=claude-opus-4-6
```

Opsional (untuk network timeout/base url):

```env
OPENAI_BASE_URL=https://api.openai.com
OPENAI_TIMEOUT_SECONDS=60

ANTHROPIC_BASE_URL=https://api.anthropic.com
ANTHROPIC_TIMEOUT_SECONDS=60

# (opsional) Panjang output ringkasan/notulen (token)
SUMMARY_MAX_TOKENS=800
```

Catatan:
- Kalau sudah diset di `.env`, kamu **tidak perlu** menulis `API_PROVIDER=...` atau `SUMMARY_MAX_TOKENS=...` di terminal.
- Menulis env var di terminal hanya untuk **override sementara per-run** (misalnya mau bikin 2 ringkasan: OpenAI dan Claude, tanpa mengubah `.env`).

## Konfigurasi Whisper (opsional)

Default bahasa `id`. Bisa diubah via `.env`:

```env
WHISPER_LANGUAGE=id
# Mac tanpa CUDA biasanya aman pakai CPU
WHISPER_DEVICE=cpu
# Untuk lebih hemat RAM/cepat di CPU:
WHISPER_COMPUTE_TYPE=int8
```

Catatan: untuk `--diarize`, compute type `float16` sering tidak cocok di CPU. Default diarization akan memakai `int8` di CPU.

Model whisper dipilih via argumen `-m` (contoh: `tiny`, `base`, `small`, `medium`, `large-v3`).

### Preset kualitas (disarankan untuk rapat)

Untuk hasil rapat yang lebih rapi/akurat, gunakan preset kualitas:

- `--quality best` (default): lebih akurat, lebih lambat
- `--quality balanced`: kompromi
- `--quality fast`: paling cepat, akurasi turun

Catatan:
- Preset `best` bisa mengaktifkan VAD dan memperketat decoding (beam search).
- Jika kamu tidak set `-m/--model`, preset `best` dapat menaikkan model default `small` menjadi `medium`.
- Untuk kontrol manual, tersedia: `--beam-size`, `--patience`, `--temperature`.

### Pakai model Whisper lokal (clone Git LFS)

Kalau download model dari internet lambat, kamu bisa **clone model CTranslate2** (khusus faster-whisper) dari Hugging Face pakai Git LFS, lalu jalankan dengan `-m /path/ke/folder-model`.

Rekomendasi cepat untuk rapat:
- Mulai dari `medium` (biasanya sudah sangat bagus untuk audio rapat yang cukup jelas).
- Naik ke `large-v3` kalau audio sulit (noise/echo/cross-talk) atau kamu butuh akurasi ekstra untuk istilah/nama.

Perkiraan ukuran file utama:
- `faster-whisper-medium`: `model.bin` ~1.4 GB
- `faster-whisper-large-v3`: `model.bin` ~2.9–3.1 GB

Contoh (macOS):

```bash
# 1) Install Git LFS
brew install git-lfs
git lfs install

# 2) Clone model faster-whisper (CTranslate2)
mkdir -p ~/Repos/Huggingface
cd ~/Repos/Huggingface
git clone https://huggingface.co/Systran/faster-whisper-medium

# (opsional) Clone large-v3 untuk kualitas maksimal
# git clone https://huggingface.co/Systran/faster-whisper-large-v3

# 3) Pastikan file besar (model.bin) sudah ter-pull
cd faster-whisper-medium
git lfs pull

# 4) Verifikasi cepat (model.bin harus besar ~GB, bukan file pointer kecil)
ls -lh model.bin
```

Pemakaian di CLI (path absolut disarankan):

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --timestamps \
	-m "/Users/<user>/Repos/Huggingface/faster-whisper-medium"
```

Contoh pakai `large-v3` (lebih lambat, lebih akurat):

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --timestamps \
	-m "/Users/<user>/Repos/Huggingface/faster-whisper-large-v3"
```

Catatan:
- Pastikan repo yang kamu clone adalah `Systran/faster-whisper-...` (bukan repo `openai/whisper-*` versi Transformers).
- Kalau `model.bin` ukurannya kecil (KB/MB), biasanya Git LFS belum menarik file aslinya → jalankan `git lfs pull`.

## Penandaan Pembicara (opsional)

Kalau rekaman rapat/podcast dan kamu ingin label seperti `SPEAKER_00`, `SPEAKER_01`, gunakan fitur diarization:

```bash
python transkrip.py -f "/path/audio.mp3" --mode transkrip --diarize
```

Contoh lain:

```bash
# dari video
python transkrip.py -f "/path/video.mp4" --mode transkrip --diarize

# dari URL
python transkrip.py -u "https://www.youtube.com/watch?v=..." --mode transkrip --diarize
```

Opsional: bantu diarization dengan perkiraan jumlah pembicara:

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --diarize --min-speakers 2 --max-speakers 6
```

Catatan penting:
- Mode `--diarize` menjalankan ASR lewat WhisperX (pipeline berbeda dari faster-whisper non-diarize), jadi **teks bisa sedikit berbeda** walaupun sumber audio sama.
- Di PyTorch 2.6+, loading model diarization/VAD sering kena safe-loading error (mis. `UnpicklingError: Weights only load failed`). Kalau ini terjadi, biasanya paling stabil pakai salah satu workaround di bawah.

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --diarize --unsafe-torch-load
```

atau set env:

```env
WHISPERX_UNSAFE_TORCH_LOAD=1
```

Gunakan hanya jika kamu percaya sumber model yang di-download (karena ini mengizinkan `torch.load(..., weights_only=False)`).

Output speaker transcript akan bertimestamp seperti:

```
[01:12.345] SPEAKER_00: Selamat pagi semuanya...
[01:18.902] SPEAKER_01: Pagi, kita mulai ya...
```

Catatan:
- Fitur ini butuh paket tambahan `whisperx`.
- Di banyak setup, diarization membutuhkan token Hugging Face untuk akses model diarization.

Install dependency diarization:

```bash
pip install -r requirements-diarize.txt
```

Set env var token:

```env
HF_TOKEN=...
```

## Cara Pakai

Semua contoh di bawah diasumsikan venv aktif.

Catatan istilah:
- Di dokumentasi ini saya pakai istilah **transkrip** (Bahasa Indonesia).
- Di CLI, nilai `--mode` yang disarankan: `transkrip` (transkrip saja) atau `lengkap` (transkrip + ringkasan).
- Untuk kompatibilitas, `transcribe` (sama dengan `transkrip`) dan `full` (sama dengan `lengkap`) juga tetap bisa.

Parameter ringkasan:
- `-t/--tipe` mengatur **gaya ringkasan** yang diminta ke AI (dipakai sebagai instruksi/prompt).
- Default: `singkat`.
- Kamu bisa isi bebas, tapi yang umum dipakai misalnya: `singkat`, `detail`, `poin`, `notulen`, `aksi`.

### 1) Dari file video

Transkrip saja (tanpa ringkasan):

```bash
python transkrip.py -f "/path/video.mp4" --mode transkrip
```

Untuk rapat (lebih akurat), tambahkan timestamp per segmen:

```bash
python transkrip.py -f "/path/video.mp4" --mode transkrip --timestamps
```

Full (transkrip + ringkasan):

```bash
python transkrip.py -f "/path/video.mp4" --mode lengkap -t singkat
```

Contoh ringkasan detail:

```bash
python transkrip.py -f "/path/video.mp4" --mode lengkap -t detail
```

### 2) Dari file audio

```bash
python transkrip.py -f "/path/audio.mp3" --mode lengkap -t detail
```

Rekomendasi rapat (kualitas tinggi):

```bash
# Default sekarang quality-first (best). Tambahkan timestamps agar mudah dirujuk.
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --timestamps
```

Jika kamu punya model medium lokal (contoh clone CTranslate2 Systran), pakai path foldernya:

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --timestamps -m "/path/to/faster-whisper-medium"
```

### 3) Dari URL (YouTube/dll)

```bash
python transkrip.py -u "https://www.youtube.com/watch?v=..." --mode transkrip
```

Untuk kualitas rapat, tambahkan:

```bash
python transkrip.py -u "https://www.youtube.com/watch?v=..." --mode transkrip --timestamps
```

### 4) Dari file teks (tanpa transkripsi)

Untuk input teks, tidak ada proses "transkripsi" (Whisper) lagi. Mode:
- `--mode transkrip`: hanya simpan/cetak teks apa adanya
- `--mode lengkap`: buat ringkasan dari teks

```bash
python transkrip.py -f "/path/transcript.txt" --mode lengkap -t singkat
```

### 5) Dari teks mentah langsung

```bash
python transkrip.py --text "Ini contoh teks panjang..." --mode lengkap -t singkat
```

## Output

- Secara default, semua output disimpan ke folder `./output/`.
- Secara default, hasil transkrip/ringkasan **tidak dicetak penuh ke console** (biar proses tetap kelihatan rapi). Jika ingin cetak hasil ke console, tambahkan `--print-results`.
- Nama file:
	- Transkrip: `transcript_<stem>.txt`
	- (Jika pakai `--timestamps`) Transkrip bertimestamp: `transcript_<stem>_ts.txt`
	- Ringkasan/notulen: `summary_<stem>_<provider>.txt` (contoh: `summary_..._openai.txt` atau `summary_..._claude.txt`)
	- (Jika pakai `--diarize`) Speaker transcript: `transcript_<stem>_speaker.txt`

## Prefetch model (opsional)

Untuk menyiapkan cache model lebih awal (berguna sebelum rapat):

```bash
# Prefetch akan mengikuti preset quality. Karena default sekarang 'best',
# jika kamu tidak set -m/--model maka ia akan prefetch medium.
python transkrip.py --prefetch

# Atau tentukan model secara eksplisit:
python transkrip.py --prefetch -m small
python transkrip.py --prefetch -m "/path/to/faster-whisper-medium"
python transkrip.py --prefetch -m "/path/to/faster-whisper-large-v3"
```

Ubah lokasi output dengan `--output-dir`:

```bash
python transkrip.py -f "/path/video.mp4" --mode lengkap --output-dir hasil
```

## Log proses

Setiap run otomatis membuat file log di folder `./log/`.

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --diarize
ls log/
```

Kamu juga bisa ubah folder log:

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --diarize --log-dir logs
```

Gunakan `--overwrite` untuk menimpa file output yang sudah ada.

## Rekomendasi (rapat)

Jika kamu ingin akurasi maksimal untuk audio rapat, gunakan model lokal `large-v3` + preset `best`.

Tanpa diarize:

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --quality best --timestamps --print-results \
	-m "/Users/<user>/Repos/Huggingface/faster-whisper-large-v3"
```

Dengan diarize (label speaker):

```bash
python transkrip.py -f "/path/rapat.mp3" --mode transkrip --quality best --timestamps --print-results --diarize \
	-m "/Users/<user>/Repos/Huggingface/faster-whisper-large-v3" --min-speakers 2 --max-speakers 8
```

Jika diarize kena error PyTorch 2.6+ saat load model (mis. `UnpicklingError: Weights only load failed`), tambahkan `--unsafe-torch-load`.

## Troubleshooting

### `ffmpeg` tidak ditemukan

Install:

```bash
brew install ffmpeg
```

### `yt-dlp` tidak ditemukan

Install salah satu:

```bash
pip install yt-dlp
# atau
brew install yt-dlp
```

### `faster-whisper` tidak terpasang / gagal load model

- Pastikan venv aktif
- Install dependency:

```bash
pip install faster-whisper
```

Jika error saat load model, coba:
- Model lebih kecil: `-m tiny` atau `-m small`
- Paksa CPU (macOS): set `WHISPER_DEVICE=cpu`
- Compute type lebih ringan: set `WHISPER_COMPUTE_TYPE=int8`

## Script Tes API Key

- Claude: `claude_key_test.py`
- OpenAI: `openai_key_test.py`
- Hugging Face (untuk diarization): `huggingface_token_test.py`

Contoh:

```bash
python openai_key_test.py
python claude_key_test.py
python huggingface_token_test.py

# Opsional: cek akses model diarization (sering gated)
python huggingface_token_test.py --model pyannote/speaker-diarization-3.1
```
