import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.io import write_submission
from src.data.splits import split_validation_for_audit, training_folds
from src.domain import Dialogue, Message
from src.evaluation.metrics import evaluate
from src.extraction.candidates import extract_candidates
from src.extraction.ranking import predict_rules, select_price


class SolutionTests(unittest.TestCase):
    def test_highest_buyer_offer_keeps_its_spelling(self):
        messages = (
            Message(False, "За 13 К возьму"),
            Message(True, "За 14 тысяч отдам"),
            Message(False, "Могу за 12 000"),
        )
        candidates = extract_candidates(messages)
        self.assertTrue(all(not messages[c.message].side for c in candidates))
        self.assertEqual(predict_rules(candidates), "13 К")

    def test_price_formats_and_non_offers(self):
        for text, expected in (
            ("За 12,5к заберу?", "12,5к"),
            ("Могу предложить сорок две тысячи рублей", "сорок две тысячи рублей"),
            ("Бюджет 200\u00a0000\u00a0₽", "200\u00a0000\u00a0₽"),
            ("Готов за 10–12 тысяч", "12 тысяч"),
            ("Мой бюджет от 8 до 10 т.р.", "10 т.р."),
            ("Бюджет на услугу от:\n3000", "3000"),
            ("За 1 лям заберу, могу за 950000", "1 лям"),
            ("За 12к заберу, доставка 500", "12к"),
            ("С доставкой за 15000 отдадите?", "15000"),
            ("Могу за 4000, в 18:00 подъеду", "4000"),
            ("Уже нашёл за 900, а у вас за 800 заберу", "800"),
            ("Не куплю за 15000, готов за 12000", "12000"),
            ("За 12к не готов покупать", "NONE"),
            ("Скидку 500 сделаете?", "NONE"),
            ("Доставка за 700 возможна?", "NONE"),
            ("Доплачу 20к при обмене", "NONE"),
            ("Заберу 12 мая", "NONE"),
        ):
            with self.subTest(text=text):
                candidates = extract_candidates((Message(False, text),))
                self.assertEqual(predict_rules(candidates), expected)

    def test_extended_amounts_keep_the_original_span_and_value(self):
        for text, span, value in (
            ("Хотелось бы в тысяч 5 уложиться", "тысяч 5", 5_000),
            ("Бюджет 25тыщ", "25тыщ", 25_000),
            ("За 42 тыс.руб отдадите?", "42 тыс.руб", 42_000),
            ("За 1 миллион 600 тысяч готов забрать", "1 миллион 600 тысяч", 1_600_000),
            ("Мой бюджет на покупку 1 млн 80", "1 млн 80", 1_080_000),
            ("За 5 млн 500.000 заберу", "5 млн 500.000", 5_500_000),
            ("Готов купить за 1 млн 200 км не проблема", "1 млн", 1_000_000),
        ):
            with self.subTest(text=text):
                candidates = extract_candidates(
                    (Message(False, text),),
                    include_reverse_thousands=True,
                    prefer_offer_nearby=True,
                    include_extended_formats=True,
                )
                self.assertIn((span, value), [(c.text, c.value) for c in candidates])
                for candidate in candidates:
                    self.assertEqual(candidate.text, text[candidate.start : candidate.end])

    def test_highest_price_must_pass_the_score_cutoff(self):
        messages = (Message(False, "За 12,5к куплю"), Message(False, "Готов за 13000"))
        candidates = extract_candidates(messages)
        scores = [{"12,5к": 0.95, "13000": 0.8}.get(c.text, 0.1) for c in candidates]
        self.assertEqual(select_price(candidates, scores, 0.5), "13000")
        self.assertEqual(select_price(candidates, scores, 0.5, score_margin=0.06), "12,5к")
        self.assertEqual(select_price(candidates, scores, 0.99), "NONE")

    def test_splits_cover_each_dialogue_once(self):
        rows = [Dialogue(str(i), "Goods", (), "5" if i < 6 else "NONE") for i in range(12)]
        for split in (training_folds, split_validation_for_audit):
            with self.subTest(split=split.__name__):
                parts = split(rows)
                self.assertGreater(len(parts), 1)
                self.assertTrue(all(parts))
                self.assertCountEqual([row for part in parts for row in part], rows)

    def test_macro_f1_requires_exact_spelling(self):
        targets = {
            "007": "13 тысяч",
            "008": "NONE",
            "009": "8.5к",
            "010": "шесть сотен",
            "011": "NONE",
        }
        predictions = {
            "007": "13 тысяч",
            "008": "1 лям",
            "009": "8,5к",
            "010": "NONE",
            "011": "NONE",
        }
        rows = [Dialogue(chat_id, "Goods", (), target) for chat_id, target in targets.items()]
        scores = evaluate(rows, predictions)
        self.assertAlmostEqual(scores.by_vertical["Goods"].f1, 1 / 3)
        self.assertAlmostEqual(scores.macro_f1, 1 / 12)

    def test_submission_preserves_ids_and_quotes_commas(self):
        rows = [
            Dialogue("007", "Goods", (Message(False, "За 12,5к"),)),
            Dialogue("008", "Goods", ()),
        ]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "answer.csv"
            write_submission(output, rows, {"007": "12,5к", "008": "NONE"})
            with output.open(encoding="utf-8", newline="") as handle:
                self.assertEqual(
                    list(csv.reader(handle)),
                    [["chat_id", "target_price"], ["007", "12,5к"], ["008", "NONE"]],
                )
            with self.assertRaises(ValueError):
                write_submission(output, rows, {"007": "12,5к", "8": "NONE"})
            with self.assertRaises(ValueError):
                write_submission(output, rows, {"007": "12500", "008": "NONE"})
