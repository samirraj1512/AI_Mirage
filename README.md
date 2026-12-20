# AI Mirage

AI Mirage is a Python text adventure in which an LLM acts as a dungeon master. It combines a recent conversation window, a running story summary, and retrieved past events to provide context for each turn.

**Stack:** Python · ChromaDB · sentence-transformers · Groq · Google Gemini

## How it works

1. The game checks the player's input and retrieves context for the next turn.
2. Working memory summarizes recent exchanges. Persistent memory searches ChromaDB for older, relevant events using sentence embeddings and a turn-based filter.
3. The prompt combines the story summary, retrieved events, recent conversation, NPC memories, active quests, and the player's action.
4. The game generates a response, checks it, extracts events and NPC interactions, and updates memory and quests. Campaign state can be saved and loaded.

Groq is used for gameplay generation, safety checks, and structured extraction; Gemini is used for recurring narrative summaries. Model responses and retrieval can be incorrect, and provider model availability may change.

## Run the project

Create a Python environment and install the dependencies:

```bash
git clone https://github.com/samirraj1512/AI_Mirage.git
cd AI_Mirage
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

For the interactive game, add `GROQ_API_KEY` and `GOOGLE_API_KEY` to a local `.env` file, then run:

```bash
python main.py
```

The separate LLM-based tester also reads `GOOGLE_API_KEY2`. API calls may incur charges or hit rate limits. The full installation and live game have not been verified in the latest local environment; check provider model availability before running.

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
python evaluation/recall.py
```

The offline tests cover memory filtering, save/load behavior, campaign isolation, and safety-response handling. A Chroma integration test runs when Chroma is installed; otherwise it is skipped. The recall script uses a small fictional fixture and a word-overlap baseline. To also run the project's embedding model locally on CPU:

```bash
python evaluation/recall.py --semantic
# After the first model download:
python evaluation/recall.py --diagnose --offline
```

The embedding model is free to run locally; its first use downloads model files to an ignored project cache unless `HF_HOME` is already set. [Evaluation results](evaluation/RESULTS.md) include retrieved event IDs, experimental local-model runs, and their limitations. The fixture is not evidence of general retrieval accuracy or generated-answer quality. Historical examples are in [test_results](test_results/).

## Project structure

| Path | Purpose |
| --- | --- |
| `core/` | Game loop, turn processing, and prompt assembly |
| `memory/` | Recent conversation, persistent events, NPC interactions, and narrative summary |
| `llm/` | Common interface and provider clients |
| `evaluation/` | Small retrieval fixture and local-model experiments |
| `tests/` | Offline regression tests and an optional Chroma integration test |

The local generative-model experiments are smoke tests, not an integrated offline gameplay mode. The current evaluation also found irrelevant retrieved events on some unanswerable examples; the distance threshold has not been validated on a larger held-out dataset.
