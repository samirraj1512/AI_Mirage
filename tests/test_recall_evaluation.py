"""Checks for the small, local story-retrieval evaluation."""
import json
import unittest

from evaluation.recall import FIXTURE, evaluate, keyword_rank


class RecallEvaluationTests(unittest.TestCase):
    def test_labels_point_to_unique_eligible_events(self):
        fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
        events = fixture['events']
        ids = [event['id'] for event in events]
        self.assertEqual(len(ids), len(set(ids)))
        cutoff = fixture['current_turn'] - fixture['recent_window']
        eligible = {event['id'] for event in events if event['turn'] < cutoff}
        for question in fixture['questions']:
            with self.subTest(question=question['id']):
                self.assertTrue(set(question['relevant_ids']) <= eligible)

    def test_evaluation_distinguishes_missing_evidence_from_empty_results(self):
        fixture = {'questions': [
            {'id': 'a', 'query': 'key', 'relevant_ids': ['e1']},
            {'id': 'b', 'query': 'dragon', 'relevant_ids': []},
        ]}
        event = {'id': 'e1', 'turn': 1, 'summary': 'A silver key.'}
        results = evaluate(fixture, lambda query: keyword_rank(query, [event]))
        self.assertTrue(results[0]['passed'])
        self.assertTrue(results[1]['passed'])
        results = evaluate(fixture, lambda query: [(event, 1.0)])
        self.assertFalse(results[1]['passed'])


if __name__ == '__main__':
    unittest.main()
