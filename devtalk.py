#!/usr/bin/env python3
"""
devtalk - Generate realistic developer conversation audio using Gemini 2.5 Pro TTS.

Reads a transcript file with lines like:
    Alice: Hey, have you seen the new API changes?
    Bob: Yeah, the breaking changes in v3 are rough.

And produces a WAV file with two distinct voices having the conversation.
"""

import argparse
import os
import re
import sys
import wave
from pathlib import Path

from google import genai
from google.genai import types

# Available Gemini TTS voices
VOICES = [
    "Enceladus", "Aoede", "Charon", "Fenrir", "Kore", "Leda", "Orus", "Puck",
    "Callirrhoe", "Autonoe", "Iapetus", "Umbriel", "Algieba", "Despina",
    "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar", "Alnilam",
    "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
    "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat", "Zephyr",
]

# Default voice pairs that sound distinct from each other
DEFAULT_VOICES = ("Enceladus", "Aoede")

# Gemini TTS limits: ~8192 input tokens. Stay well under with ~5000 chars per chunk.
MAX_CHUNK_CHARS = 5000

SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # 16-bit
CHANNELS = 1


def parse_transcript(text: str) -> list[tuple[str, str]]:
    """Parse transcript into [(speaker, line), ...] pairs.

    Expects format:
        Speaker: dialogue text
    Lines not matching this pattern are skipped with a warning.
    """
    lines = []
    pattern = re.compile(r"^(\w+)\s*:\s*(.+)$")
    for i, raw_line in enumerate(text.strip().splitlines(), 1):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        m = pattern.match(raw_line)
        if m:
            lines.append((m.group(1), m.group(2).strip()))
        else:
            print(f"  warning: skipping line {i} (no 'Speaker: ...' format): {raw_line[:60]}", file=sys.stderr)
    return lines


def discover_speakers(lines: list[tuple[str, str]]) -> list[str]:
    """Return unique speakers in order of first appearance."""
    seen = set()
    speakers = []
    for speaker, _ in lines:
        if speaker not in seen:
            seen.add(speaker)
            speakers.append(speaker)
    return speakers


def chunk_transcript(lines: list[tuple[str, str]], max_chars: int = MAX_CHUNK_CHARS) -> list[list[tuple[str, str]]]:
    """Split transcript lines into chunks that fit within the character limit.

    Never splits mid-line. Each chunk is a list of (speaker, text) pairs.
    """
    chunks = []
    current_chunk = []
    current_len = 0

    for speaker, text in lines:
        line_str = f"{speaker}: {text}\n"
        line_len = len(line_str)

        if current_len + line_len > max_chars and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_len = 0

        current_chunk.append((speaker, text))
        current_len += line_len

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def build_chunk_text(chunk: list[tuple[str, str]], speakers: list[str]) -> str:
    """Build the prompt text for a chunk, including the TTS instruction."""
    speaker_list = " and ".join(speakers)
    header = f"TTS the following conversation between {speaker_list}:\n\n"
    body = "\n".join(f"{speaker}: {text}" for speaker, text in chunk)
    return header + body


def generate_audio(
    client: genai.Client,
    text: str,
    speakers: list[str],
    voice_map: dict[str, str],
) -> bytes:
    """Call Gemini TTS and return raw PCM audio bytes."""
    speaker_configs = [
        types.SpeakerVoiceConfig(
            speaker=speaker,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice_map[speaker]
                )
            ),
        )
        for speaker in speakers
    ]

    response = client.models.generate_content(
        model="gemini-2.5-pro-preview-tts",
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speaker_configs
                )
            ),
        ),
    )

    return response.candidates[0].content.parts[0].inline_data.data


def write_wav(path: str, pcm_data: bytes) -> None:
    """Write raw PCM data to a WAV file."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_data)


def main():
    parser = argparse.ArgumentParser(
        description="Generate developer conversation audio using Gemini 2.5 Pro TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example transcript (transcript.txt):
    Alice: Hey, have you looked at the new React server components?
    Bob: Yeah, they completely change how you think about data fetching.
    Alice: Right? No more useEffect chains for loading data.

Usage:
    %(prog)s transcript.txt -o conversation.wav
    %(prog)s transcript.txt --voice1 Puck --voice2 Kore -o output.wav
    %(prog)s --list-voices
        """,
    )
    parser.add_argument("transcript", nargs="?", help="Path to transcript file")
    parser.add_argument("-o", "--output", default="output.wav", help="Output WAV file (default: output.wav)")
    parser.add_argument("--voice1", default=DEFAULT_VOICES[0], help=f"Voice for first speaker (default: {DEFAULT_VOICES[0]})")
    parser.add_argument("--voice2", default=DEFAULT_VOICES[1], help=f"Voice for second speaker (default: {DEFAULT_VOICES[1]})")
    parser.add_argument("--list-voices", action="store_true", help="List available voices and exit")

    args = parser.parse_args()

    if args.list_voices:
        print("Available Gemini TTS voices:")
        for v in VOICES:
            print(f"  {v}")
        sys.exit(0)

    if not args.transcript:
        parser.error("transcript file is required (use --list-voices to see available voices)")

    # Check API key
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        print("Get a key at https://aistudio.google.com and run:", file=sys.stderr)
        print('  export GEMINI_API_KEY="your-key-here"', file=sys.stderr)
        sys.exit(1)

    # Validate voices
    for voice in (args.voice1, args.voice2):
        if voice not in VOICES:
            print(f"Error: unknown voice '{voice}'. Use --list-voices to see options.", file=sys.stderr)
            sys.exit(1)

    # Read and parse transcript
    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        print(f"Error: file not found: {transcript_path}", file=sys.stderr)
        sys.exit(1)

    text = transcript_path.read_text()
    lines = parse_transcript(text)
    if not lines:
        print("Error: no valid transcript lines found. Expected format: 'Speaker: text'", file=sys.stderr)
        sys.exit(1)

    speakers = discover_speakers(lines)
    if len(speakers) > 2:
        print(f"Error: Gemini TTS supports max 2 speakers, found {len(speakers)}: {speakers}", file=sys.stderr)
        print("Edit the transcript to use only 2 speaker names.", file=sys.stderr)
        sys.exit(1)

    # Map speakers to voices
    voice_map = {speakers[0]: args.voice1}
    if len(speakers) > 1:
        voice_map[speakers[1]] = args.voice2

    print(f"Speakers: {', '.join(f'{s} → {voice_map[s]}' for s in speakers)}")

    # Chunk the transcript
    chunks = chunk_transcript(lines)
    print(f"Transcript: {len(lines)} lines, {len(chunks)} chunk(s)")

    # Generate audio
    client = genai.Client(api_key=api_key)
    all_pcm = bytearray()

    for i, chunk in enumerate(chunks, 1):
        chunk_text = build_chunk_text(chunk, speakers)
        print(f"Generating chunk {i}/{len(chunks)} ({len(chunk)} lines, {len(chunk_text)} chars)...")

        try:
            pcm_data = generate_audio(client, chunk_text, speakers, voice_map)
            all_pcm.extend(pcm_data)
        except Exception as e:
            print(f"Error generating chunk {i}: {e}", file=sys.stderr)
            sys.exit(1)

    # Write output
    write_wav(args.output, bytes(all_pcm))
    duration_secs = len(all_pcm) / (SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS)
    print(f"Done! Wrote {args.output} ({duration_secs:.1f}s)")


if __name__ == "__main__":
    main()
