"""
Whisper transcription pipeline for podcast audio files.

Supports mp3, wav, m4a, and any format ffmpeg can decode. Saves the
plain-text transcript next to the other transcripts in data/transcripts/.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import whisper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".webm"}
DEFAULT_MODEL = "medium"
DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / "data" / "transcripts"


def transcribe_audio(
    audio_path: str | Path,
    model_size: str = DEFAULT_MODEL,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    language: Optional[str] = None,
    temperature: float = 0.0,
) -> Path:
    """
    Transcribe a podcast audio file using OpenAI Whisper and save as .txt.

    Args:
        audio_path:  Path to the audio file (mp3, wav, m4a, …).
        model_size:  Whisper checkpoint: 'tiny', 'base', 'small', 'medium', 'large'.
        output_dir:  Directory where the transcript .txt will be written.
        language:    BCP-47 language code (e.g. 'en').  Auto-detected when None.
        temperature: Sampling temperature for Whisper decoding (0 = greedy).

    Returns:
        Path to the saved transcript file.

    Raises:
        FileNotFoundError: If the audio file does not exist.
        ValueError:        If the file extension is not supported.
        RuntimeError:      If Whisper transcription fails.
    """
    audio_path = Path(audio_path).resolve()

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{audio_path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{audio_path.stem}.txt"

    logger.info("Loading Whisper model '%s' …", model_size)
    model = whisper.load_model(model_size)

    decode_options: dict = {"verbose": False, "temperature": temperature}
    if language:
        decode_options["language"] = language

    logger.info("Transcribing '%s' …", audio_path.name)
    t0 = time.perf_counter()

    try:
        result = model.transcribe(str(audio_path), **decode_options)
    except Exception as exc:
        raise RuntimeError(
            f"Whisper transcription failed for '{audio_path}': {exc}"
        ) from exc

    elapsed = time.perf_counter() - t0
    transcript_text: str = result["text"].strip()

    if not transcript_text:
        logger.warning("Whisper returned an empty transcript for '%s'.", audio_path.name)

    output_path.write_text(transcript_text, encoding="utf-8")
    logger.info(
        "Transcript saved to '%s'  (%.1f s, ~%d words)",
        output_path,
        elapsed,
        len(transcript_text.split()),
    )
    return output_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe a podcast audio file with OpenAI Whisper."
    )
    parser.add_argument("audio_path", help="Path to the audio file.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size  (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for transcripts  (default: %(default)s).",
    )
    parser.add_argument("--language", default=None, help="Language code, e.g. 'en'.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Decoding temperature (default: %(default)s).",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    path = transcribe_audio(
        args.audio_path,
        model_size=args.model,
        output_dir=args.output_dir,
        language=args.language,
        temperature=args.temperature,
    )
    print(f"Transcript written to: {path}")
