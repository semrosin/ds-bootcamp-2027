import unittest

from src.domain import Message
from src.extraction.candidates import extract_candidates
from src.extraction.ranking import predict_rules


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
