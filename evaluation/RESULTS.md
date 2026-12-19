# Local story retrieval: initial check

This is a small debugging exercise, not a benchmark of game performance. The hand-written fixture has six questions with one labeled eligible event each, one unknown fact, and one fact present only in the recent window. Events in the recent window are excluded from the older-event candidates. A non-empty result for a no-eligible-answer case is counted as a failure, even though the full game's recent context could answer the latter question.

| Retrieval method | Labeled event in top 3 | No older event returned when none was labeled |
| --- | --- | --- |
| Word overlap | 6/6 | 2/2 |
| Local sentence embeddings | 6/6 | 0/2 |

The semantic path returned unrelated older events for both no-eligible-answer cases. These examples suggest the current cutoff deserves investigation, but are too few and too artificial to establish a useful threshold or claim one method is better. The word-overlap baseline uses the question alone; the semantic path also includes a fixed recent summary, as the game does. The comparison therefore changes more than the ranking method.

The run used CPU, Python 3.11, `sentence-transformers` 6.3.0, and `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The script uses cosine distance and the game's current `0.8` threshold. Chroma 1.5.9 uses cosine by default for new collections using this embedding function; older or differently configured stores can use another metric. This script ranks vectors directly, not through Chroma, and does not generate answers. Run `python evaluation/recall.py --semantic --offline` after the model is cached to inspect the event IDs, texts, and scores locally.
