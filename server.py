import logging
from functools import lru_cache
from io import BytesIO
from threading import Lock
from typing import Annotated, Literal
from unicodedata import normalize

import av
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps
from pydantic import BaseModel, Field
from sentencepiece import SentencePieceProcessor
from sherpa_onnx import OfflineRecognizer

from local_translation import IndicTranslator, SentenceTooLong
from prepare_models import (
    MODELS_DIR, REVIEW_DIR, SPEECH_DIR, SPEECH_FILES, TRANSLATION_FILES,
    review_model_ready, translation_dir,
)

ort.disable_telemetry_events()

logger = logging.getLogger(__name__)
app = FastAPI(title="Bangla Voice Translator", docs_url=None, redoc_url=None)
inference_lock = Lock()
review_lock = Lock()

MAX_AUDIO_BYTES = 64 * 1024 * 1024
MAX_AUDIO_SECONDS = 5 * 60
SAMPLE_RATE = 16_000
ASR_SEGMENT_SECONDS = 20
CODEC_PADDING_SAMPLES = SAMPLE_RATE // 10
AUDIO_FORMATS = "wav,mp3,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,flac,aiff,aac,caf"


class TranslationRequest(BaseModel):
    text: str = Field(max_length=30_000)
    target: Literal["en", "hi"]
    preserve_lines: bool = False


def model_files_ready():
    return all(
        (SPEECH_DIR / name).is_file() for name in SPEECH_FILES
    ) and all(
        (translation_dir(target) / name).is_file()
        for target in ("en", "hi") for name in TRANSLATION_FILES
    )


@lru_cache(maxsize=1)
def speech_model():
    return OfflineRecognizer.from_transducer(
        encoder=str(SPEECH_DIR / "int8/encoder.onnx"),
        decoder=str(SPEECH_DIR / "int8/decoder.onnx"),
        joiner=str(SPEECH_DIR / "int8/joiner.onnx"),
        tokens=str(SPEECH_DIR / "tokens.txt"),
        sample_rate=SAMPLE_RATE,
        num_threads=4,
        decoding_method="modified_beam_search",
        max_active_paths=8,
        hotwords_score=4.0,
    )


@lru_cache(maxsize=1)
def speech_tokenizer():
    return SentencePieceProcessor(model_file=str(SPEECH_DIR / "bpe.model"))


@lru_cache(maxsize=1)
def review_model():
    return WhisperModel(
        str(REVIEW_DIR), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True
    )


def encode_word_hints(hints):
    phrases = dict.fromkeys(
        part.strip() for part in normalize("NFC", hints).replace("\n", ",").split(",")
        if part.strip()
    )
    encoded = []
    for phrase in phrases:
        tokens = speech_tokenizer().encode(phrase, out_type=str)
        if tokens and all(
            token not in {"<unk>", "<s>", "</s>"} and "/" not in token and ":" not in token
            for token in tokens
        ):
            encoded.append(" ".join(tokens))
    return "/".join(encoded) or None


@lru_cache(maxsize=2)
def translation_model(target):
    return IndicTranslator(translation_dir(target), target)


def resampled_frames(container):
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    for frame in container.decode(audio=0):
        frame.pts = None
        yield from resampler.resample(frame)
    yield from resampler.resample(None)


def decode_audio(blob, recording=False):
    clip_samples = SAMPLE_RATE * MAX_AUDIO_SECONDS
    samples = np.empty(clip_samples + CODEC_PADDING_SAMPLES, dtype=np.float32)
    length = 0
    try:
        with av.open(BytesIO(blob), options={"format_whitelist": AUDIO_FORMATS}) as container:
            if not container.streams.audio:
                raise HTTPException(422, "Choose a file with an audio track.")
            limit = clip_samples
            if not recording and container.streams.audio[0].codec_context.name in {"aac", "mp3", "mp3float"}:
                # These codecs can add padding beyond the original audio duration.
                limit += CODEC_PADDING_SAMPLES
            for converted in resampled_frames(container):
                end = length + converted.samples
                if end > limit:
                    if not recording:
                        raise HTTPException(413, "Use an audio clip of 5 minutes or less.")
                    # Browser timers and the phone recorder can finish just after the limit.
                    samples[length:limit] = converted.to_ndarray()[0, :limit - length]
                    length = limit
                    break
                samples[length:end] = converted.to_ndarray()[0]
                length = end
    except (av.error.FFmpegError, ValueError) as error:
        raise HTTPException(422, "Could not read the audio. Try WAV, MP3, M4A, Ogg or WebM.") from error

    audio = samples[:min(length, clip_samples)]
    if length < SAMPLE_RATE // 4 or np.max(np.abs(audio)) < 0.001:
        raise HTTPException(422, "No speech detected. Try a clearer recording.")
    return audio


def speech_clips(samples, max_seconds):
    if len(samples) <= max_seconds * SAMPLE_RATE:
        return [samples]
    chunks = get_speech_timestamps(
        samples, max_speech_duration_s=max_seconds, min_silence_duration_ms=650
    )
    return [samples[chunk["start"]:chunk["end"]] for chunk in chunks]


def recognize(samples, word_hints=""):
    model = speech_model()
    hotwords = encode_word_hints(word_hints) if word_hints else None
    transcript = []
    for clip in speech_clips(samples, ASR_SEGMENT_SECONDS):
        stream = model.create_stream(hotwords)
        stream.accept_waveform(SAMPLE_RATE, clip)
        model.decode_stream(stream)
        text = stream.result.text.strip()
        if text:
            transcript.append(text)
    return "\n".join(transcript)


def recognize_review(samples, word_hints=""):
    model = review_model()
    transcript = []
    for clip in speech_clips(samples, 30):
        segments, _ = model.transcribe(
            clip, language="bn", task="transcribe", beam_size=1,
            condition_on_previous_text=False, hotwords=word_hints.strip() or None,
        )
        transcript.extend(segment.text.strip() for segment in segments if segment.text.strip())
    return "\n".join(transcript)


@app.get("/api/health")
def health():
    return {"ready": model_files_ready(), "review_ready": review_model_ready()}


@app.post("/api/transcribe")
def transcribe(
    audio: UploadFile,
    recording: Annotated[bool, Form()] = False,
    word_hints: Annotated[str, Form(max_length=300)] = "",
    mode: Annotated[Literal["fast", "review"], Form()] = "fast",
):
    try:
        blob = audio.file.read(MAX_AUDIO_BYTES + 1)
    finally:
        audio.file.close()
    if len(blob) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Choose an audio file of 64 MB or less.")
    if not model_files_ready():
        raise HTTPException(503, "Models are missing. Run python prepare_models.py on the computer.")
    if mode == "review" and not review_model_ready():
        raise HTTPException(503, "Run python prepare_models.py --second-pass on the computer first.")
    samples = decode_audio(blob, recording=recording)
    try:
        if mode == "review":
            with review_lock:
                transcript = recognize_review(samples, word_hints)
        else:
            with inference_lock:
                transcript = recognize(samples, word_hints)
    except Exception as error:
        logger.exception("Local transcription failed")
        raise HTTPException(500, "Transcription failed. Check the server log and try again.") from error

    if not any("\u0985" <= char <= "\u09b9" for char in transcript):
        raise HTTPException(422, "No Bangla speech detected. Try a clearer recording.")
    return {"transcript": transcript}


@app.post("/api/translate")
def translate(request: TranslationRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(422, "Enter some Bangla text to translate.")
    if not model_files_ready():
        raise HTTPException(503, "Models are missing. Run python prepare_models.py on the computer.")
    try:
        with inference_lock:
            translated = translation_model(request.target).translate(text, request.preserve_lines)
    except SentenceTooLong as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        logger.exception("Local translation failed")
        raise HTTPException(500, "Translation failed. Check the server log and try again.") from error
    if not translated:
        raise HTTPException(422, "No translation was generated. Try a shorter phrase.")
    return {"translation": translated}


app.mount("/", StaticFiles(directory=MODELS_DIR.parent / "web", html=True))
