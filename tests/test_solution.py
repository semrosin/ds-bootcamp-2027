import unittest

from src.domain import Message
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

    def test_highest_price_must_pass_the_score_cutoff(self):
        messages = (Message(False, "За 12,5к куплю"), Message(False, "Готов за 13000"))
        candidates = extract_candidates(messages)
        scores = [{"12,5к": 0.95, "13000": 0.8}.get(c.text, 0.1) for c in candidates]
        self.assertEqual(select_price(candidates, scores, 0.5), "13000")
        self.assertEqual(select_price(candidates, scores, 0.5, score_margin=0.06), "12,5к")
        self.assertEqual(select_price(candidates, scores, 0.99), "NONE")
