"""Sarvam AI speech adapter: speech-to-text (Saaras) and text-to-speech (Bulbul) over REST.

Only this file knows about Sarvam. The web app talks to `SpeechProvider`, so swapping to another
vendor (e.g. ElevenLabs) means writing one new class with the same two methods.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

import config

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


class SpeechError(RuntimeError):
    """A speech request failed; the message is safe to show to the user."""


@dataclass
class SttResult:
    text: str
    language: str | None
    ms: float
    audio_seconds: float
    cost_usd: float


@dataclass
class TtsResult:
    audio_wav: bytes
    language: str
    ms: float
    chars: int
    cost_usd: float


class SpeechProvider(Protocol):
    name: str

    def transcribe(self, audio: bytes, content_type: str, audio_seconds: float,
                   keyterms: list[str] | None = None) -> SttResult: ...

    def synthesize(self, text: str) -> TtsResult: ...


def stt_cost_usd(audio_seconds: float) -> float:
    return audio_seconds / 60 * config.SARVAM_STT_INR_PER_MIN * config.USD_PER_INR


def tts_cost_usd(chars: int, model: str = config.SARVAM_TTS_MODEL) -> float:
    if model not in config.SARVAM_TTS_INR_PER_1K_CHARS:
        raise KeyError(f"No price for {model} in config.SARVAM_TTS_INR_PER_1K_CHARS")
    return chars / 1000 * config.SARVAM_TTS_INR_PER_1K_CHARS[model] * config.USD_PER_INR


def tts_language(text: str) -> str:
    """Hindi voice for Devanagari text, Indian English otherwise (Roman-script Hinglish reads fine in en-IN)."""
    return "hi-IN" if DEVANAGARI.search(text) else "en-IN"


class SarvamSpeech:
    name = "sarvam"

    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        key = api_key or os.getenv("SARVAM_API_KEY")
        if not key:
            raise SpeechError("SARVAM_API_KEY is not set. Add it to .env locally or to the host's environment.")
        self.client = client or httpx.Client(base_url=config.SARVAM_BASE_URL, timeout=config.SARVAM_TIMEOUT_S)
        self.headers = {"api-subscription-key": key}

    def _post(self, path: str, **kwargs) -> dict:
        try:
            r = self.client.post(path, headers=self.headers, **kwargs)
        except httpx.HTTPError as e:
            raise SpeechError(f"Sarvam {path} request failed: {type(e).__name__}") from e
        if r.status_code != 200:
            # Sarvam returns a JSON error body; keep it short and never echo the key.
            raise SpeechError(f"Sarvam {path} returned {r.status_code}: {r.text[:300]}")
        return r.json()

    def transcribe(self, audio: bytes, content_type: str, audio_seconds: float,
                   keyterms: list[str] | None = None) -> SttResult:
        """keyterms bias recognition toward names the caller is likely to say (e.g. the borrower's name)."""
        t0 = time.perf_counter()
        # Browsers send e.g. "audio/webm;codecs=opus"; Sarvam accepts only the bare type ("audio/webm").
        mime = content_type.split(";")[0].strip().lower() or "audio/webm"
        ext = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/wav": "wav"}.get(mime, "webm")
        body = self._post("/speech-to-text",
                          files={"file": (f"turn.{ext}", audio, mime)},
                          data={"model": config.SARVAM_STT_MODEL, "mode": config.SARVAM_STT_MODE,
                                "language_code": "unknown",
                                **({"keyterms": json.dumps(keyterms[:50])} if keyterms else {})})
        return SttResult(text=(body.get("transcript") or "").strip(), language=body.get("language_code"),
                         ms=(time.perf_counter() - t0) * 1000, audio_seconds=audio_seconds,
                         cost_usd=stt_cost_usd(audio_seconds))

    def synthesize(self, text: str) -> TtsResult:
        t0 = time.perf_counter()
        language = tts_language(text)
        body = self._post("/text-to-speech", json={
            "text": text[:2500], "language_code": language, "model": config.SARVAM_TTS_MODEL,
            "speaker": config.SARVAM_TTS_SPEAKER, "speech_sample_rate": config.SARVAM_TTS_SAMPLE_RATE})
        audios = body.get("audios") or []
        if not audios:
            raise SpeechError("Sarvam text-to-speech returned no audio.")
        wav = b"".join(base64.b64decode(a) for a in audios[:1])
        return TtsResult(audio_wav=wav, language=language, ms=(time.perf_counter() - t0) * 1000,
                         chars=len(text), cost_usd=tts_cost_usd(len(text)))
