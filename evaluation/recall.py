"""Compare a simple word-overlap baseline and local semantic retrieval.

Run from the project root: python evaluation/recall.py [--semantic]
The semantic option uses the project's embedding model and a cosine-distance cutoff.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
from collections import Counter
from functools import lru_cache


ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).with_name('story_recall.json')
MODEL_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
STOPWORDS = {'a', 'an', 'the', 'to', 'of', 'at', 'for', 'was', 'is', 'did',
             'what', 'where', 'who', 'how', 'much', 'after', 'from', 'and',
             'when', 'in', 'on', 'with', 'should', 'happen'}


def words(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


def keyword_rank(query, events):
    """Rank positive token overlap, breaking ties by original event order."""
    query_words = set(words(query))
    ranked = []
    for event in events:
        counts = Counter(words(event['summary']))
        score = sum(1 for word in query_words if word in counts)
        if score:
            ranked.append((event, float(score)))
    return sorted(ranked, key=lambda item: -item[1])[:3]


def semantic_ranker(events):
    # Keep model downloads inside the ignored project cache, not the Conda base environment.
    os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
                                revision=MODEL_REVISION, device='cpu')
    vectors = model.encode([event['summary'] for event in events], normalize_embeddings=False)

    @lru_cache(maxsize=None)
    def distances(query):
        query_vector = model.encode([query], normalize_embeddings=False)[0]
        candidates = []
        for event, vector in zip(events, vectors):
            dot = math.fsum(float(a) * float(b) for a, b in zip(query_vector, vector))
            norm_a = math.sqrt(math.fsum(float(a) ** 2 for a in query_vector))
            norm_b = math.sqrt(math.fsum(float(b) ** 2 for b in vector))
            distance = 1.0 - dot / (norm_a * norm_b) if norm_a and norm_b else 1.0
            candidates.append((event, distance))
        return sorted(candidates, key=lambda item: item[1])

    def rank(query, threshold=0.8):
        return [item for item in distances(query) if item[1] < threshold][:3]
    return rank


def evaluate(fixture, rank):
    results = []
    for question in fixture['questions']:
        ranked = rank(question['query'])
        expected = set(question['relevant_ids'])
        found = {event['id'] for event, _ in ranked}
        results.append({
            'id': question['id'],
            'query': question['query'],
            'expected': sorted(expected),
            'retrieved': [{'id': event['id'], 'summary': event['summary'], 'score': round(score, 4)}
                          for event, score in ranked],
            'passed': bool(expected & found) if expected else not ranked,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic', action='store_true', help='also run the local embedding model')
    parser.add_argument('--offline', action='store_true', help='use cached model files without network requests')
    parser.add_argument('--diagnose', action='store_true', help='compare query inputs and distance cutoffs')
    args = parser.parse_args()
    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
    fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
    cutoff = fixture['current_turn'] - fixture['recent_window']
    events = [event for event in fixture['events'] if event['turn'] < cutoff]
    systems = [('keyword', lambda query: keyword_rank(query, events))]
    if args.semantic or args.diagnose:
        semantic_rank = semantic_ranker(events)
        systems.append(('semantic', lambda query: semantic_rank(
            fixture['recent_history'] + '\nPlayer: ' + query)))
    for name, rank in systems:
        results = evaluate(fixture, rank)
        answerable = [result for result in results if result['expected']]
        abstention = [result for result in results if not result['expected']]
        print(f'\n{name}: recall@3 {sum(r["passed"] for r in answerable)}/{len(answerable)}; '
              f'empty results {sum(r["passed"] for r in abstention)}/{len(abstention)}')
        for result in results:
            ids = ', '.join(item['id'] for item in result['retrieved']) or '(none)'
            expected = ', '.join(result['expected']) or '(none)'
            print(f'  {result["id"]}: got {ids}; expected {expected}; '
                  f'{"PASS" if result["passed"] else "MISS"}')
            for item in result['retrieved']:
                print(f'    {item["id"]} [{item["score"]}]: {item["summary"]}')

    if args.diagnose:
        print('\nDiagnostic sweep (same fixture; not a tuned or validated threshold):')
        for use_history in (False, True):
            for threshold in (0.4, 0.5, 0.6, 0.7, 0.8):
                def rank_diagnostic(query):
                    text = fixture['recent_history'] + '\nPlayer: ' + query if use_history else query
                    return semantic_rank(text, threshold=threshold)

                results = evaluate(fixture, rank_diagnostic)
                answerable = [result for result in results if result['expected']]
                no_label = [result for result in results if not result['expected']]
                print(f'  {"history + question" if use_history else "question only"}; '
                      f'cutoff {threshold}: recall@3 {sum(r["passed"] for r in answerable)}/{len(answerable)}; '
                      f'empty {sum(r["passed"] for r in no_label)}/{len(no_label)}')


if __name__ == '__main__':
    main()
