import unittest

from local_translation import preserve_taka


class TakaTranslationTests(unittest.TestCase):
    def test_preserves_taka_amounts_in_english_and_hindi(self):
        source = "চায়ের দাম নব্বই টাকা আর বিস্কুটের দাম পনেরো টাকা।"
        self.assertEqual(
            preserve_taka(source, "Tea costs ninety rupees and biscuits fifteen rupees.", "eng_Latn"),
            "Tea costs ninety taka and biscuits fifteen taka.",
        )
        self.assertEqual(
            preserve_taka(source, "चाय की कीमत नब्बे रुपये और बिस्कुट की कीमत पंद्रह रुपये है।", "hin_Deva"),
            "चाय की कीमत नब्बे टका और बिस्कुट की कीमत पंद्रह टका है।",
        )

    def test_preserves_digits_and_reorders_currency_prefix(self):
        self.assertEqual(
            preserve_taka("বইটির দাম ২০০ টাকা।", "The book costs Rs. 200.", "eng_Latn"),
            "The book costs 200 taka.",
        )

    def test_preserves_explicit_rupees_in_mixed_currency_source(self):
        source = "একশ টাকা এবং দশ ভারতীয় রুপি।"
        translation = "One hundred taka and ten Indian rupees."
        self.assertEqual(preserve_taka(source, translation, "eng_Latn"), translation)

    def test_repairs_unique_mixed_currency_amounts_in_either_order(self):
        source = "দাম ২০০ টাকা এবং ১০ ভারতীয় রুপি।"
        self.assertEqual(
            preserve_taka(source, "10 rupees and Rs. 200", "eng_Latn"),
            "10 rupees and 200 taka",
        )
        self.assertEqual(
            preserve_taka(source, "२०० रुपये और १० रुपये", "hin_Deva"),
            "२०० टका और १० रुपये",
        )

    def test_leaves_ambiguous_mixed_currency_amounts_alone(self):
        translation = "10 rupees and 10 rupees"
        self.assertEqual(
            preserve_taka("১০ টাকা এবং ১০ রুপি।", translation, "eng_Latn"),
            translation,
        )

    def test_keeps_non_currency_uses_of_taka_as_money(self):
        translation = "I have no money."
        self.assertEqual(
            preserve_taka("আমার কাছে টাকা নেই।", translation, "eng_Latn"),
            translation,
        )


if __name__ == "__main__":
    unittest.main()
