# Cohere Transcribe — Real-Time Microphone Transcription

Console app that captures audio from your microphone and transcribes it in
real-time using [CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) (2B parameter ASR model, 14 languages).

## Prerequisites

- Python 3.10+
- A Hugging Face account with access to the model (accept the license on the model page)
- `huggingface-cli login` (or `HF_TOKEN` env var) for the first model download
- CUDA GPU strongly recommended (RTX 5090/4090/3090 etc.)
  - For RTX 50-series (Blackwell): `pip install torch --upgrade --force-reinstall --index-url https://download.pytorch.org/whl/cu128`
  - CPU works but is significantly slower

## Setup

```bash
git clone <this-repo> && cd tts
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Quick Start

```bash
# Default: VAD mode, English, auto-detects microphone
python transcribe_mic.py

# Console-only (no transcript file)
python transcribe_mic.py --no-log
```

## Modes

### VAD mode (default)

Buffers audio while you speak and transcribes when you pause. Best for natural conversation.

```bash
python transcribe_mic.py --mode vad
python transcribe_mic.py --mode vad --silence-duration 2.0   # wait longer before transcribing
```

### Chunk mode

Records fixed-duration segments (default 5s) regardless of speech patterns. Simpler, always works.

```bash
python transcribe_mic.py --mode chunk
python transcribe_mic.py --mode chunk --chunk 3    # 3-second chunks
python transcribe_mic.py --mode chunk --chunk 10   # 10-second chunks
```

## All Options

| Flag | Description |
|------|-------------|
| `--mode vad\|chunk` | Transcription mode (default: `vad`) |
| `--language XX` / `-l XX` | Language code: en de fr it es pt el nl pl ar vi zh ja ko (default: `en`) |
| `--device N` / `-d N` | Audio input device index (see `--list-devices`) |
| `--list-devices` | List available audio input devices and exit |
| `--test-mic` | Show live mic levels (no model needed) — use to verify audio works |
| `--chunk N` / `-c N` | Chunk mode: seconds per chunk (default: `5`) |
| `--silence-duration N` | VAD mode: seconds of silence to end a segment (default: `1.5`) |
| `--output FILE` / `-o FILE` | Save transcript to custom file |
| `--no-log` | Don't save transcript to file (console only) |
| `--model-path PATH` | Load model from a local directory (skip download) |
| `--cache-dir PATH` | HuggingFace cache directory |
| `--cpu` | Force CPU inference |

## Troubleshooting

- **No audio detected / always silent**: Run `python transcribe_mic.py --test-mic` to check mic levels. If flat, try a different device with `--device N`.
- **Model re-downloads every time**: On Windows without Developer Mode, HF cache symlinks are broken. Use `--model-path` to point directly to the snapshot directory.
- **`RuntimeError: value cannot be converted to type c10::Half`**: The model uses bfloat16 by default. If you see this, update to the latest version of this script.
- **RTX 50-series warnings**: Install PyTorch with cu128 support: `pip install torch --upgrade --force-reinstall --index-url https://download.pytorch.org/whl/cu128`

## How It Works

1. Auto-calibrates silence threshold by recording 2s of ambient noise
2. Opens a 16 kHz mono audio stream from your microphone
3. In VAD mode: buffers audio blocks, detects speech/silence transitions
4. In chunk mode: records fixed-duration segments
5. Saves audio to a temp WAV file and calls `model.transcribe()`
6. Prints timestamped results to console and optionally to a log file
7. Segments longer than 30s are auto-flushed (VAD mode)

## Notes

- First run downloads ~4 GB of model weights; subsequent runs use the cache
- Transcript files are saved as `transcript_YYYYMMDD_HHMMSS.txt` by default
- 14 languages supported: English, German, French, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese, Korean

