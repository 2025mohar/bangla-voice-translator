import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_DIR = Path(__file__).resolve().parent / ".models"
SPEECH_DIR = MODELS_DIR / "bangla-zipformer"
SPEECH_CHECKPOINT = "SayedShaun/bangla-zipformer-onnx"
SPEECH_REVISION = "d3698b7410692c27d99592235fca2bfa824d0940"
SPEECH_FILES = ("int8/encoder.onnx", "int8/decoder.onnx", "int8/joiner.onnx", "tokens.txt", "bpe.model")
REVIEW_DIR = MODELS_DIR / "bangla-whisper-medium"
REVIEW_CHECKPOINT = "OmiKhan/bangla-asr-whisper-medium-ct2"
REVIEW_REVISION = "4dec732bf32206b26fa72f13600e1c11e1ec2ad0"
REVIEW_FILES = ("model.bin", "config.json", "tokenizer.json", "processor_config.json", "vocabulary.json")
TRANSLATION_CHECKPOINTS = {
    "en": ("hari31416/indictrans2-indic-en-dist-200M-ONNX-int8", "a7ecdc0ba73148c6e1d051ca372332471d8aff4f"),
    "hi": ("hari31416/indictrans2-indic-indic-dist-320M-ONNX-int8", "b04956dee2f2a3e06e44bf09f8d654a6b81af99a"),
}
TRANSLATION_FILES = (
    "encoder_model.onnx",
    "encoder_model.onnx.data",
    "decoder_model.onnx",
    "decoder_shared.onnx.data",
    "decoder_with_past_model.onnx",
    "generation_config.json",
    "tokenizer_src.json",
    "tokenizer_tgt.json",
    "tokenizer_meta.json",
)


def translation_dir(target):
    return MODELS_DIR / ("indictrans2-" + target)


def prepare_speech():
    if all((SPEECH_DIR / file).is_file() for file in SPEECH_FILES):
        return
    print("Downloading the Bangla speech model", flush=True)
    snapshot_download(
        SPEECH_CHECKPOINT,
        revision=SPEECH_REVISION,
        token=False,
        local_dir=SPEECH_DIR,
        allow_patterns=SPEECH_FILES,
    )


def prepare_translation(target):
    destination = translation_dir(target)
    if all((destination / file).is_file() for file in TRANSLATION_FILES):
        return
    print(f"Downloading the {target} translation model", flush=True)
    checkpoint, revision = TRANSLATION_CHECKPOINTS[target]
    snapshot_download(
        checkpoint,
        revision=revision,
        token=False,
        local_dir=destination,
        allow_patterns=[*TRANSLATION_FILES, "LICENSE", "NOTICE.md"],
    )


def review_model_ready():
    return all((REVIEW_DIR / name).is_file() for name in REVIEW_FILES)


def prepare_review():
    if review_model_ready():
        return
    print("Downloading the optional second-pass speech model", flush=True)
    snapshot_download(
        REVIEW_CHECKPOINT,
        revision=REVIEW_REVISION,
        token=False,
        local_dir=REVIEW_DIR,
        allow_patterns=REVIEW_FILES,
    )


def main():
    parser = argparse.ArgumentParser(description="Download the models for local Bangla Voice Translator.")
    parser.add_argument("--second-pass", action="store_true", help="also download the optional review model")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        speech = pool.submit(prepare_speech)
        list(pool.map(prepare_translation, TRANSLATION_CHECKPOINTS))
        speech.result()
    if args.second_pass:
        prepare_review()
    print(f"Models ready in {MODELS_DIR}", flush=True)


if __name__ == "__main__":
    main()
