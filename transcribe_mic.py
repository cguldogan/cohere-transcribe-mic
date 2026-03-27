"""
Real-time microphone transcription using CohereLabs/cohere-transcribe-03-2026.

Two modes:
  vad   (default) -- voice-activity-detection: buffers while you speak, transcribes on silence
  chunk           -- fixed-duration chunks (e.g. 5s), simpler but less natural
"""

import sys
import os
import queue
import tempfile
import argparse
import glob
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

SAMPLE_RATE = 16000

# Chunk mode defaults
CHUNK_SECONDS = 5

# VAD mode defaults
BLOCK_DURATION = 0.3        # seconds per audio block
SILENCE_DURATION = 1.5      # seconds of silence to end a speech segment
MIN_SPEECH_DURATION = 0.5   # minimum speech to bother transcribing
MAX_SPEECH_DURATION = 30.0  # force transcription after this many seconds

# Absolute floor for silence detection
SILENCE_RMS = 0.0001

SUPPORTED_LANGUAGES = [
    "en", "de", "fr", "it", "es", "pt", "el", "nl", "pl", "ar", "vi", "zh", "ja", "ko",
]


def list_audio_devices():
    """Print available audio input devices."""
    print("Available audio input devices:")
    print("-" * 60)
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            default_in = sd.default.device[0]
            marker = " (*)" if i == default_in else ""
            print(f"  [{i}] {dev['name']} (channels: {dev['max_input_channels']}){marker}")
    print()
    print("(*) = default input device")
    print()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time microphone transcription with Cohere Transcribe"
    )
    parser.add_argument(
        "--language", "-l",
        default="en",
        choices=SUPPORTED_LANGUAGES,
        help="Language code for transcription (default: en)",
    )
    parser.add_argument(
        "--device", "-d",
        type=int,
        default=None,
        help="Audio input device index (use --list-devices to see options)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit",
    )
    parser.add_argument(
        "--test-mic",
        action="store_true",
        help="Test microphone: show live audio levels and exit",
    )
    parser.add_argument(
        "--mode", "-m",
        default="vad",
        choices=["vad", "chunk"],
        help="Transcription mode: 'vad' (speak/pause detection, default) or 'chunk' (fixed-duration)",
    )
    parser.add_argument(
        "--chunk", "-c",
        type=float,
        default=CHUNK_SECONDS,
        help=f"Chunk mode: duration per chunk in seconds (default: {CHUNK_SECONDS})",
    )
    parser.add_argument(
        "--silence-duration",
        type=float,
        default=SILENCE_DURATION,
        help=f"VAD mode: seconds of silence to end a segment (default: {SILENCE_DURATION})",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="HuggingFace cache directory (e.g. D:\\hf\\hub). Overrides HF_HOME.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Local path to model snapshot directory (skips all downloading).",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Save transcript to this file (default: transcript_YYYYMMDD_HHMMSS.txt)",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable saving transcript to file (console only)",
    )
    return parser.parse_args()


def find_local_snapshot():
    """Find a local cached snapshot of the model to avoid re-downloading."""
    hf_home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    candidates = [
        hf_home,
        "D:\\hf",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
    ]
    for base in candidates:
        pattern = os.path.join(base, "hub", "models--CohereLabs--cohere-transcribe-03-2026", "snapshots", "*")
        snapshots = sorted(glob.glob(pattern))
        if snapshots:
            snap = snapshots[-1]
            if glob.glob(os.path.join(snap, "*.safetensors")) or glob.glob(os.path.join(snap, "*.bin")):
                return snap
    return None


def load_model(force_cpu=False, cache_dir=None, model_path=None):
    """Load the Cohere Transcribe model and processor."""
    model_id = "CohereLabs/cohere-transcribe-03-2026"

    if not model_path:
        model_path = find_local_snapshot()

    if model_path:
        print(f"Using local model: {model_path}")
        source = model_path
    else:
        print("No local snapshot found, will download from HuggingFace...")
        source = model_id

    if force_cpu:
        device = "cpu"
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    print(f"Loading model on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(
        source, trust_remote_code=True, cache_dir=cache_dir, local_files_only=bool(model_path)
    )
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        source, trust_remote_code=True, dtype=dtype, cache_dir=cache_dir, local_files_only=bool(model_path)
    ).to(device)
    model.eval()
    print("Model loaded.\n")
    return processor, model


def transcribe_audio(model, processor, audio_data, language):
    """Save audio to a temp WAV, transcribe it, and clean up."""
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    try:
        os.close(tmp_fd)
        sf.write(tmp_path, audio_data, SAMPLE_RATE)
        texts = model.transcribe(
            processor=processor,
            audio_files=[tmp_path],
            language=language,
        )
        return texts[0].strip() if texts else ""
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def resolve_audio_device(requested):
    """Resolve audio device index, picking a valid one if none specified."""
    if requested is not None:
        return requested
    default_dev = sd.default.device[0]
    if default_dev >= 0:
        return default_dev
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            return i
    print("ERROR: No audio input device found.")
    sys.exit(1)


def main():
    args = parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    audio_device = resolve_audio_device(args.device)
    device_info = sd.query_devices(audio_device, "input")

    # --test-mic mode: just show live levels and exit
    if args.test_mic:
        print(f"Testing mic: {device_info['name']}")
        print("Speak into your microphone. You should see the bar move.")
        print("Press Ctrl+C to stop.\n")
        try:
            while True:
                data = sd.rec(int(SAMPLE_RATE * 0.5), samplerate=SAMPLE_RATE,
                              channels=1, dtype="float32", device=audio_device)
                sd.wait()
                rms = float(np.sqrt(np.mean(data ** 2)))
                peak = float(np.max(np.abs(data)))
                bar = "#" * min(int(rms * 2000), 50)
                sys.stdout.write(f"\r  rms={rms:.6f}  peak={peak:.6f}  [{bar:<50}]")
                sys.stdout.flush()
        except KeyboardInterrupt:
            print("\n\nMic test done.")
        return

    # Calibrate: measure 2 seconds of ambient noise to set silence threshold
    print(f"Audio device  : {device_info['name']}")
    print("Calibrating... stay quiet for 2 seconds...")
    cal_data = sd.rec(int(SAMPLE_RATE * 2), samplerate=SAMPLE_RATE,
                      channels=1, dtype="float32", device=audio_device)
    sd.wait()
    ambient_rms = float(np.sqrt(np.mean(cal_data ** 2)))
    # Set silence threshold to 3x ambient noise (or the minimum default)
    silence_threshold = max(ambient_rms * 3, SILENCE_RMS)
    print(f"Ambient noise : rms={ambient_rms:.6f}")
    print(f"Silence thresh: rms={silence_threshold:.6f} (auto)")
    print()

    processor, model = load_model(
        force_cpu=args.cpu, cache_dir=args.cache_dir, model_path=args.model_path
    )

    # Set up transcript file
    log_file = None
    log_path = None
    if not args.no_log:
        log_path = args.output or f"transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        log_file = open(log_path, "a", encoding="utf-8")
        log_file.write(f"# Transcript started {datetime.now().isoformat()}\n")
        log_file.write(f"# Language: {args.language}\n\n")

    print(f"Audio device  : {device_info['name']}")
    print(f"Language      : {args.language}")
    print(f"Mode          : {args.mode}")
    if args.mode == "chunk":
        print(f"Chunk duration: {args.chunk}s")
    else:
        print(f"Silence dur.  : {args.silence_duration}s")
    if log_file:
        print(f"Transcript    : {os.path.abspath(log_path)}")
    print()
    print("=" * 55)
    print("  Listening... speak into your microphone.")
    if args.mode == "chunk":
        print(f"  Recording in {args.chunk}s chunks, then transcribing.")
    else:
        print("  Speak normally. Transcribes when you pause.")
    print("  Press Ctrl+C to stop.")
    print("=" * 55)
    print()

    if args.mode == "chunk":
        _run_chunk_mode(args, model, processor, audio_device, silence_threshold, log_file, log_path)
    else:
        _run_vad_mode(args, model, processor, audio_device, silence_threshold, log_file, log_path)


def _emit(text, log_file):
    """Print a timestamped line and optionally write to log."""
    ts = datetime.now().strftime("%H:%M:%S")
    sys.stdout.write(f"\r  [{ts}] {text}{'':20}\n")
    sys.stdout.flush()
    if log_file:
        log_file.write(f"[{ts}] {text}\n")
        log_file.flush()


def _run_chunk_mode(args, model, processor, audio_device, silence_threshold, log_file, log_path):
    """Fixed-duration chunk recording mode."""
    chunk_samples = int(SAMPLE_RATE * args.chunk)

    try:
        while True:
            sys.stdout.write(f"\r  ** recording ({args.chunk}s) ")
            sys.stdout.flush()

            audio_data = sd.rec(
                chunk_samples, samplerate=SAMPLE_RATE,
                channels=1, dtype="float32", device=audio_device,
            )
            sd.wait()

            audio_flat = audio_data[:, 0]
            rms = float(np.sqrt(np.mean(audio_flat ** 2)))

            level_bar = "#" * min(int(rms * 500), 40)
            sys.stdout.write(f"\r  mic level: [{level_bar:<40}] rms={rms:.4f}")
            sys.stdout.flush()

            if rms < silence_threshold:
                sys.stdout.write(f"\r  (silence, skipped){'':30}\n")
                sys.stdout.flush()
                continue

            sys.stdout.write(f"\r  ** transcribing...{'':30}")
            sys.stdout.flush()

            text = transcribe_audio(model, processor, audio_flat, args.language)
            if text:
                _emit(text, log_file)
            else:
                sys.stdout.write(f"\r  (no speech detected){'':30}\n")
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\nStopped. Goodbye!")
    finally:
        _close_log(log_file, log_path)


def _run_vad_mode(args, model, processor, audio_device, silence_threshold, log_file, log_path):
    """Voice-activity-detection mode: buffer speech, transcribe on silence."""
    audio_queue = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[audio warning: {status}]", file=sys.stderr)
        audio_queue.put(indata[:, 0].copy())

    block_size = int(SAMPLE_RATE * BLOCK_DURATION)
    silence_blocks_needed = int(args.silence_duration / BLOCK_DURATION)
    min_speech_blocks = int(MIN_SPEECH_DURATION / BLOCK_DURATION)
    max_speech_blocks = int(MAX_SPEECH_DURATION / BLOCK_DURATION)

    speech_buffer = []
    silence_counter = 0
    is_speaking = False

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32",
        blocksize=block_size, device=audio_device, callback=audio_callback,
    ):
        try:
            while True:
                block = audio_queue.get()
                rms = float(np.sqrt(np.mean(block ** 2)))

                if rms > silence_threshold:
                    if not is_speaking:
                        is_speaking = True
                        sys.stdout.write("\r  [listening...]")
                        sys.stdout.flush()
                    speech_buffer.append(block)
                    silence_counter = 0

                    if len(speech_buffer) >= max_speech_blocks:
                        audio_data = np.concatenate(speech_buffer)
                        text = transcribe_audio(model, processor, audio_data, args.language)
                        if text:
                            _emit(text, log_file)
                        speech_buffer = []
                        silence_counter = 0
                        is_speaking = False
                else:
                    if is_speaking:
                        speech_buffer.append(block)
                        silence_counter += 1

                        if silence_counter >= silence_blocks_needed:
                            if len(speech_buffer) >= min_speech_blocks:
                                sys.stdout.write("\r  [transcribing...]")
                                sys.stdout.flush()
                                audio_data = np.concatenate(speech_buffer)
                                text = transcribe_audio(model, processor, audio_data, args.language)
                                if text:
                                    _emit(text, log_file)
                                else:
                                    sys.stdout.write("\r                        \r")
                                    sys.stdout.flush()

                            speech_buffer = []
                            silence_counter = 0
                            is_speaking = False

        except KeyboardInterrupt:
            print("\n\nStopped. Goodbye!")
        finally:
            _close_log(log_file, log_path)


def _close_log(log_file, log_path):
    if log_file:
        log_file.write(f"\n# Transcript ended {datetime.now().isoformat()}\n")
        log_file.close()
        print(f"Transcript saved to: {os.path.abspath(log_path)}")


if __name__ == "__main__":
    main()
