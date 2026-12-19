# Portfolio roadmap

The goal is to make AI Mirage easy to run, test, explain, and evaluate for SDE and AI/ML roles. Each milestone should have a real implementation and evidence before it is described as an achievement.

1. **Reliability baseline:** deterministic offline tests, correct memory boundaries and save/load state, clean startup, and clear setup instructions. Regression tests now cover memory, campaign isolation, saving, and safety handling; broader coverage remains.
2. **Reproducible evaluation:** a local Chroma test now checks one filtering case using fixed vectors. Next, build a small labeled set of narrative recall questions and report retrieval and answer results with a documented baseline, inputs, and limitations. Keep model-judged results separate from deterministic checks.
3. **Operational robustness:** validate configuration and structured model outputs; handle provider and storage errors explicitly; test recovery and campaign isolation.
4. **Developer experience:** provide a reproducible environment, automated checks, and a concise architecture walkthrough. Verify a clean installation and document supported versions.
5. **Portfolio presentation:** publish a concise demo and evidence-backed results only after the corresponding work is complete. Record personal ownership separately from project-level contributions.

## Candidate project descriptions

These describe the current project at a technical level; adapt verbs to your actual contributions and do not claim unmeasured results.

- Built a Python text adventure that combines recent conversation summaries with ChromaDB event retrieval to supply narrative context to an LLM. Evidence: `memory/working_memory.py`, `memory/memory_manager.py`, `memory/persistent_memory.py`.
- Implemented campaign persistence for game state, recent exchanges, narrative summaries, and a per-story vector store. Evidence: `core/game_loop.py`, `memory/persistent_memory.py`.
- Added offline regression tests for the recent-memory cutoff and turn restoration when loading saved games. Evidence: `tests/test_memory_continuity.py`.

These are starting points rather than impact claims. No retrieval accuracy, latency, usage, or deployment figures have been verified.
