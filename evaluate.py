"""Evaluate local Bangla speech recognition on public read and conversational clips."""

import argparse
import json
import re
import unicodedata
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import urlopen

from fastapi import HTTPException

from server import decode_audio, recognize

DATASET = "meetkai/bengali-asr-eval"
DATASETS = ("fleurs_bn_in", "cv17_bn", "svq_bn_bd")
CACHE = Path(__file__).resolve().parent / ".eval-cache"


def fetch(url, path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=45) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def examples(dataset, count, offset):
    cache = CACHE / dataset
    query = urlencode(
        {"dataset": DATASET, "config": dataset, "split": "test", "offset": offset, "length": count}
    )
    rows = fetch(
        "https://datasets-server.huggingface.co/rows?" + query,
        cache / f"rows-{offset}-{count}.json",
    )
    for entry in json.loads(rows)["rows"]:
        row = entry["row"]
        audio = fetch(row["audio"][0]["src"], cache / f"{entry['row_idx']}.flac")
        yield row["id"], row["transcription"], row["duration"], audio


def words(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"[^\w\u0980-\u09ff]+|_", " ", normalized).split()


def edit_distance(reference, prediction):
    row = list(range(len(prediction) + 1))
    for index, expected in enumerate(reference, 1):
        current = [index]
        for column, actual in enumerate(prediction, 1):
            current.append(min(
                row[column] + 1,
                current[-1] + 1,
                row[column - 1] + (actual != expected),
            ))
        row = current
    return row[-1]


def evaluate(dataset, count, offset):
    word_errors = reference_words = char_errors = reference_chars = 0
    seconds = compute = 0.0
    no_transcript = clips = 0
    for _, reference, duration, audio in examples(dataset, count, offset):
        start = perf_counter()
        try:
            prediction = recognize(decode_audio(audio))
        except HTTPException as error:
            if error.status_code != 422:
                raise
            prediction = ""
        compute += perf_counter() - start
        expected, actual = words(reference), words(prediction)
        expected_chars, actual_chars = "".join(expected), "".join(actual)
        word_errors += edit_distance(expected, actual)
        char_errors += edit_distance(expected_chars, actual_chars)
        reference_words += len(expected)
        reference_chars += len(expected_chars)
        no_transcript += not actual
        seconds += duration
        clips += 1
    return {
        "dataset": dataset,
        "clips": clips,
        "audio_seconds": round(seconds, 1),
        "processing_seconds": round(compute, 1),
        "word_error_rate": round(word_errors / reference_words, 4),
        "character_error_rate": round(char_errors / reference_chars, 4),
        "empty_transcripts": no_transcript,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.count <= 100 or args.offset < 0:
        parser.error("use a count of 1–100 and a nonnegative offset")
    for dataset in args.dataset:
        print(json.dumps(evaluate(dataset, args.count, args.offset)), flush=True)


if __name__ == "__main__":
    main()
