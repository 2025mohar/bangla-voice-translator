"""Offline inference for the IndicTrans2 ONNX encoder and cached decoder."""

import json
import re
from collections import Counter
from unicodedata import decimal, normalize

import numpy as np
import onnxruntime as ort
from IndicTransToolkit import IndicProcessor
from tokenizers import Tokenizer

TARGET_LANGUAGES = {"en": "eng_Latn", "hi": "hin_Deva"}
MAX_SOURCE_TOKENS = 160
MAX_DECODER_TOKENS = 256
TAKA_SOURCE = re.compile(r"(?<![\u0980-\u09ff])টাকা(?:র|য\u09bc|তে)?(?![\u0980-\u09ff])")
EXPLICIT_RUPEE_SOURCE = re.compile(r"র[ুূ]প[িী]|ভারত[ীি]য\u09bc|নেপাল[িী]|₹|\b(?:inr|rupees?)\b", re.IGNORECASE)
RUPEE_PREFIX = re.compile(r"(?:(?<!\w)(?:rs\.?|inr)|₹)\s*(\d+(?:[,.]\d+)*)", re.IGNORECASE)
RUPEE_ENGLISH = re.compile(r"(?<!\w)(?:rupees?|rs\.?|inr)(?!\w)|₹", re.IGNORECASE)
RUPEE_HINDI = re.compile(r"(?<![\u0900-\u097f])(?:र[ुू]पय(?:े|ा|ों)|रुपए)(?![\u0900-\u097f])")


AMOUNT = r"\d+(?:[,.]\d+)*"
SOURCE_AMOUNT = re.compile(
    rf"(?P<amount>{AMOUNT})\s*(?:(?P<taka>টাকা)(?![\u0980-\u09ff])|"
    r"(?:ভারতীয়\s+)?রুপি|(?:Indian\s+)?rupees?\b|INR\b|₹)",
    re.IGNORECASE,
)
TRANSLATED_AMOUNT = re.compile(
    rf"(?:₹|\b(?:Rs\.?|INR))\s*(?P<after>{AMOUNT})"
    rf"|(?P<before>{AMOUNT})\s*(?P<unit>taka\b|टका|rupees?\b|रुपये|रुपया|रुपए|₹)",
    re.IGNORECASE,
)


def normalize_amount(value):
    return "".join(str(decimal(char)) if char.isdecimal() else char for char in value)


def preserve_mixed_currency(source, translation, unit):
    source_amounts = list(SOURCE_AMOUNT.finditer(source))
    source_counts = Counter(normalize_amount(match["amount"]) for match in source_amounts)
    if not any(not match["taka"] for match in source_amounts):
        return translation
    taka_amounts = {
        amount
        for match in source_amounts
        if match["taka"]
        and source_counts[amount := normalize_amount(match["amount"])] == 1
    }
    output_counts = Counter(
        normalize_amount(match["after"] or match["before"])
        for match in TRANSLATED_AMOUNT.finditer(translation)
    )

    def replace(match):
        amount = match["after"] or match["before"]
        key = normalize_amount(amount)
        if key in taka_amounts and output_counts[key] == 1:
            return f"{amount} {unit}"
        return match[0]

    return TRANSLATED_AMOUNT.sub(replace, translation)


class SentenceTooLong(Exception):
    pass


def preserve_taka(source, translation, target):
    if not TAKA_SOURCE.search(source):
        return translation

    unit = "taka" if target == "eng_Latn" else "टका"
    if EXPLICIT_RUPEE_SOURCE.search(source):
        return preserve_mixed_currency(source, translation, unit)

    translation = RUPEE_PREFIX.sub(lambda match: f"{match[1]} {unit}", translation)
    translation = RUPEE_ENGLISH.sub(unit, translation)
    if target == "hin_Deva":
        translation = RUPEE_HINDI.sub(unit, translation)
    return translation


class IndicTranslator:
    def __init__(self, folder, target):
        self.target = TARGET_LANGUAGES[target]
        self.source_tokenizer = Tokenizer.from_file(str(folder / "tokenizer_src.json"))
        self.target_tokenizer = Tokenizer.from_file(str(folder / "tokenizer_tgt.json"))
        self.vocabulary = json.loads((folder / "tokenizer_meta.json").read_text())
        generation = json.loads((folder / "generation_config.json").read_text())
        self.start = generation["decoder_start_token_id"]
        self.end = generation["eos_token_id"]

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.encoder, self.decoder, self.cached_decoder = (
            ort.InferenceSession(
                str(folder / filename), sess_options=options, providers=["CPUExecutionProvider"]
            )
            for filename in ("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx")
        )
        self.cache_names = [
            tensor.name
            for tensor in self.cached_decoder.get_inputs()
            if tensor.name.startswith("past_key_values.")
        ]

    def translate(self, text, preserve_lines=False):
        processor = IndicProcessor(inference=True)
        text = normalize("NFC", text)
        lines = text.splitlines() if preserve_lines else [text]
        translated = []
        for line in lines:
            sentences = re.split(r"(?<=[।.!?])\s+|\n+", line)
            translated.append(" ".join(
                self._translate_sentence(sentence, processor)
                for sentence in sentences if sentence.strip()
            ))
        return "\n".join(translated)

    def _translate_sentence(self, text, processor):
        tagged, = processor.preprocess_batch(
            [text], src_lang="ben_Beng", tgt_lang=self.target
        )
        source = self.source_tokenizer.encode(tagged)
        if len(source.ids) > MAX_SOURCE_TOKENS:
            return self._translate_in_halves(text, processor)

        ids = self._supported_ids(source.ids, "src_dict_size")
        mask = np.asarray([source.attention_mask], dtype=np.int64)
        encoded, = self.encoder.run(
            ["last_hidden_state"],
            {"input_ids": np.asarray([ids], dtype=np.int64), "attention_mask": mask},
        )

        outputs = self.decoder.run(None, {
            "input_ids": np.asarray([[self.start]], dtype=np.int64),
            "encoder_hidden_states": encoded,
            "encoder_attention_mask": mask,
        })
        tokens = []
        for _ in range(MAX_DECODER_TOKENS - 1):
            token = int(np.argmax(outputs[0][0, -1]))
            if token == self.end:
                break
            tokens.append(token)
            outputs = self.cached_decoder.run(None, {
                "input_ids": np.asarray([[token]], dtype=np.int64),
                "encoder_attention_mask": mask,
                **dict(zip(self.cache_names, outputs[1:], strict=True)),
            })
        else:
            # Retry with shorter input before the decoder runs out of positions.
            return self._translate_in_halves(text, processor)

        decoded = self.target_tokenizer.decode(
            self._supported_ids(tokens, "tgt_dict_size"), skip_special_tokens=True
        )
        translated, = processor.postprocess_batch([decoded], lang=self.target)
        return preserve_taka(text, translated.strip(), self.target)

    def _translate_in_halves(self, text, processor):
        # Discard this attempt's placeholder map before starting either half.
        processor.postprocess_batch([""], lang=self.target)
        words = text.split()
        if len(words) < 2:
            raise SentenceTooLong("Split very long words or unbroken text before translating.")
        middle = len(words) // 2
        halves = (" ".join(words[:middle]), " ".join(words[middle:]))
        return " ".join(self._translate_sentence(half, processor) for half in halves)

    def _supported_ids(self, ids, size_key):
        size = self.vocabulary[size_key]
        unknown = self.vocabulary["unk_id"]
        return [token if token < size else unknown for token in ids]
