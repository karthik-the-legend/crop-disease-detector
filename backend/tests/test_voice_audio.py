# ================================================================
# backend\tests\test_voice_audio.py
# Guards voice_handler.load_audio().
#
# Whisper's own audio loader shells out to an `ffmpeg` executable. pip
# never installs one, so on a host without it every /diagnose-voice
# request failed with FileNotFoundError: 'ffmpeg'. load_audio() decodes
# with PyAV (which bundles the ffmpeg libraries) instead.
#
# Uses a generated WAV file, so it never loads the Whisper model.
# Run: pytest backend/tests/test_voice_audio.py -v
# ================================================================
import math
import struct
import wave

import numpy as np

from backend.voice_handler import load_audio


def _write_wav(path, seconds, rate, channels):
    """A 440Hz tone at half amplitude, 16-bit PCM."""
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            sample = int(0.5 * 32767 * math.sin(2 * math.pi * 440 * i / rate))
            frames += struct.pack("<" + "h" * channels, *([sample] * channels))
        w.writeframes(bytes(frames))


def test_stereo_44k_becomes_16k_mono_float32(tmp_path):
    path = tmp_path / "note.wav"
    _write_wav(path, seconds=1.0, rate=44100, channels=2)

    audio = load_audio(str(path))

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    # 1s resampled to Whisper's 16kHz; allow a few samples of resampler edge.
    assert abs(len(audio) - 16000) < 100
    # ffmpeg's default stereo->mono matrix applies 1/sqrt(2) gain (0.5 -> ~0.71),
    # same as the `ffmpeg -ac 1` Whisper used to run. Just check it's audible
    # and unclipped here; the mono test pins the exact scale.
    assert 0.3 < float(np.abs(audio).max()) < 1.0


def test_mono_keeps_its_scale_and_needs_no_ffmpeg_executable(tmp_path, monkeypatch):
    """
    The whole point: decoding must not depend on an ffmpeg on PATH. Also pins
    int16 -> float32 scaling: a half-amplitude tone must come back at ~0.5
    (a misread sample format would be silent, clipped or wildly off).
    """
    path = tmp_path / "note.wav"
    _write_wav(path, seconds=0.5, rate=16000, channels=1)
    monkeypatch.setenv("PATH", "")

    audio = load_audio(str(path))

    assert abs(len(audio) - 8000) < 100
    assert 0.45 < float(np.abs(audio).max()) < 0.55
