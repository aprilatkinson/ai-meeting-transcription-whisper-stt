from pathlib import Path
from dotenv import load_dotenv
import os

from openai import OpenAI
from pydub import AudioSegment


# -----------------------------
# CONFIG
# -----------------------------
AUDIO_PATH = Path("audio/WI007clip.mp3")


# -----------------------------
# SETUP
# -----------------------------
def setup():
    """
    Loads environment variables, initializes OpenAI client,
    and ensures required folders exist.
    """
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found. Put it in your .env file.")

    Path("outputs").mkdir(exist_ok=True)
    Path("audio").mkdir(exist_ok=True)

    client = OpenAI(api_key=api_key)

    print("✅ OpenAI client initialized and folders exist.")
    return client


# -----------------------------
# AUDIO INSPECTION
# -----------------------------
def inspect_audio(path: Path):
    """
    Loads audio using pydub and prints basic metadata.
    This validates ffmpeg + audio loading before transcription.
    """
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    audio = AudioSegment.from_file(path)
    duration_sec = len(audio) / 1000

    print("\n✅ Audio loaded successfully")
    print(f"File: {path}")
    print(f"Duration: {duration_sec:.2f} seconds")
    print(f"Channels: {audio.channels}")
    print(f"Frame rate (Hz): {audio.frame_rate}")

def chunk_audio(audio_path: Path, chunk_ms: int = 10_000) -> list[Path]:
    """
    Splits audio into fixed-length chunks and saves them to audio/chunks/.
    Returns list of chunk file paths.
    """
    chunks_dir = Path("audio/chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    audio = AudioSegment.from_file(audio_path)

    chunk_paths: list[Path] = []
    for i, start_ms in enumerate(range(0, len(audio), chunk_ms)):
        end_ms = min(start_ms + chunk_ms, len(audio))
        chunk = audio[start_ms:end_ms]

        chunk_path = chunks_dir / f"chunk_{i:04d}_{start_ms}ms_{end_ms}ms.mp3"
        chunk.export(chunk_path, format="mp3")
        chunk_paths.append(chunk_path)

    print(f"\n✅ Created {len(chunk_paths)} chunks in {chunks_dir}/")
    return chunk_paths

def format_ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm"""
    ms = int(round(seconds * 1000))
    hh = ms // 3_600_000
    ms %= 3_600_000
    mm = ms // 60_000
    ms %= 60_000
    ss = ms // 1000
    ms %= 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}"


def transcribe_file_text(client, file_path: Path, prompt: str | None = None) -> str:
    """Transcribe a single audio file chunk and return plain text."""
    with open(file_path, "rb") as audio_file:
        kwargs = dict(
            model="gpt-4o-mini-transcribe",
            file=audio_file,
            response_format="text",
        )
        if prompt:
            kwargs["prompt"] = prompt

        t = client.audio.transcriptions.create(**kwargs)

    return t


def transcribe_chunks_with_timestamps(client, chunk_paths: list[Path], chunk_ms: int, prompt: str | None = None) -> list[dict]:
    """
    Transcribe each chunk and attach timestamps based on chunk offset.
    Returns list of items: {start, end, text, chunk_file}
    """
    results: list[dict] = []

    for i, chunk_path in enumerate(chunk_paths):
        start_sec = (i * chunk_ms) / 1000
        end_sec = start_sec + (chunk_ms / 1000)

        print(f"Transcribing chunk {i+1}/{len(chunk_paths)}: {chunk_path.name}")
        text = transcribe_file_text(client, chunk_path, prompt=prompt).strip()

        results.append({
            "start": start_sec,
            "end": end_sec,
            "start_ts": format_ts(start_sec),
            "end_ts": format_ts(end_sec),
            "text": text,
            "chunk_file": str(chunk_path),
        })

    return results

import json

def export_txt(items: list[dict], out_path: Path):
    lines = []
    for it in items:
        lines.append(f"[{it['start_ts']} → {it['end_ts']}] {it['text']}")
    out_path.write_text("\n\n".join(lines), encoding="utf-8")
    print(f"✅ Wrote TXT: {out_path}")


def export_json(items: list[dict], out_path: Path):
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Wrote JSON: {out_path}")


def export_srt(items: list[dict], out_path: Path):
    def srt_ts(ts: str) -> str:
        # convert "HH:MM:SS.mmm" -> "HH:MM:SS,mmm"
        return ts.replace(".", ",")

    blocks = []
    for i, it in enumerate(items, start=1):
        start = srt_ts(it["start_ts"])
        end = srt_ts(it["end_ts"])
        text = it["text"].strip()
        blocks.append(f"{i}\n{start} --> {end}\n{text}\n")

    out_path.write_text("\n".join(blocks).strip() + "\n", encoding="utf-8")
    print(f"✅ Wrote SRT: {out_path}")

# -----------------------------
# TRANSCRIPTION + TIMESTAMPS
# -----------------------------
def transcription_with_timestamps(client, audio_path: Path):
    """
    Transcribe audio and print segment-level timestamps.
    Uses response_format="json" (compatible with gpt-4o-mini-transcribe).
    """
    print("\n--- Running transcription with timestamps (json) ---")

    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=audio_file,
            response_format="json"
        )

    # Convert Pydantic object -> plain dict (so we can safely use .get)
    data = transcription.model_dump()

    print("\n✅ Transcription complete\n")
    text = data.get("text", "")
    print("Full text preview:\n")
    print(text[:400] + ("..." if len(text) > 400 else ""))

    print("\nSegments (start → end):\n")
    segments = data.get("segments", []) or []
    for seg in segments[:10]:  # first 10 segments
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        seg_text = (seg.get("text", "") or "").strip()
        print(f"[{start:6.2f}s → {end:6.2f}s] {seg_text}")

    return data


# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    client = setup()
    inspect_audio(AUDIO_PATH)

    chunk_ms = 10_000
    chunk_paths = chunk_audio(AUDIO_PATH, chunk_ms=chunk_ms)

    # ---- Unguided (no prompt) ----
    unguided_items = transcribe_chunks_with_timestamps(
        client=client,
        chunk_paths=chunk_paths,
        chunk_ms=chunk_ms,
        prompt=None
    )

    print("\n--- UNGUIDED transcript preview (first 3) ---\n")
    for item in unguided_items[:3]:
        print(f"[{item['start_ts']} → {item['end_ts']}] {item['text']}\n")

    # ---- Guided (with prompt) ----
    guided_prompt = (
        "This is an interview/meeting transcript with two speakers: INFORMANT and FIELDWORKER. "
        "Keep speaker tags when they are clearly implied. "
        "Use the correct term 'witched' / 'witching wells' (also known as 'water witching'). "
        "Preserve filler words like 'uh' and short acknowledgements like 'mm-hmm' when present. "
        "Keep numbers as spoken (e.g., 'ten bucks')."
    )

    guided_items = transcribe_chunks_with_timestamps(
        client=client,
        chunk_paths=chunk_paths,
        chunk_ms=chunk_ms,
        prompt=guided_prompt
    )

    print("\n--- GUIDED transcript preview (first 3) ---\n")
    for item in guided_items[:3]:
        print(f"[{item['start_ts']} → {item['end_ts']}] {item['text']}\n")

    # ---- Export both versions ----
    out_dir = Path("outputs")

    export_txt(unguided_items, out_dir / "transcript_unguided.txt")
    export_json(unguided_items, out_dir / "transcript_unguided.json")
    export_srt(unguided_items, out_dir / "transcript_unguided.srt")

    export_txt(guided_items, out_dir / "transcript_guided.txt")
    export_json(guided_items, out_dir / "transcript_guided.json")
    export_srt(guided_items, out_dir / "transcript_guided.srt")
