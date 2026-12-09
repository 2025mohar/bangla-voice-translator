import io
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile

from server import transcribe


class TranscriptionModesTests(unittest.TestCase):
    def test_fast_mode_works_without_the_optional_model(self):
        with (
            patch("server.model_files_ready", return_value=True),
            patch("server.review_model_ready", return_value=False),
            patch("server.decode_audio", return_value=object()),
            patch("server.recognize", return_value="আমি বাংলায় কথা বলি।"),
            patch("server.recognize_review") as review,
        ):
            result = transcribe(UploadFile(io.BytesIO(b"audio")))
        self.assertEqual(result["transcript"], "আমি বাংলায় কথা বলি।")
        review.assert_not_called()

    def test_review_mode_uses_the_second_model_and_word_hints(self):
        samples = object()
        with (
            patch("server.model_files_ready", return_value=True),
            patch("server.review_model_ready", return_value=True),
            patch("server.decode_audio", return_value=samples),
            patch("server.recognize") as fast,
            patch("server.recognize_review", return_value="চট্টগ্রাম") as review,
        ):
            result = transcribe(UploadFile(io.BytesIO(b"audio")), word_hints="চট্টগ্রাম", mode="review")
        self.assertEqual(result["transcript"], "চট্টগ্রাম")
        review.assert_called_once_with(samples, "চট্টগ্রাম")
        fast.assert_not_called()

    def test_review_mode_prompts_for_setup_when_model_is_missing(self):
        with (
            patch("server.model_files_ready", return_value=True),
            patch("server.review_model_ready", return_value=False),
            self.assertRaises(HTTPException) as raised,
        ):
            transcribe(UploadFile(io.BytesIO(b"audio")), mode="review")
        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("prepare_models.py --second-pass", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
