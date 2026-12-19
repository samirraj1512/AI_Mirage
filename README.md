# AI Mirage – The Dungeon Master Game

**AI Mirage** is a text-based role-playing game that uses large language models (LLMs) to generate a story. It combines recent conversation summaries with retrieved past events to help the game remember earlier choices.

The Python code separates memory management, model clients, and game logic. It uses Groq and Google models for different tasks; model availability and API pricing can change.

---

## Evidence and testing

Run the deterministic, offline regression tests with:

```bash
python -m unittest discover -s tests -v
```

Most tests use fakes and cover memory boundaries, campaign isolation, save/load behavior, and safety-response handling. A Chroma integration test uses hand-written vectors and runs when `chromadb` is installed; otherwise it is skipped. These tests do not evaluate model quality or require API keys.

Historical gameplay and summary snapshots are available in `test_results/`. They are examples, not a reproducible benchmark or proof of accuracy.

### Local story recall check

Run `python evaluation/recall.py` for a word-overlap baseline on a small fictional story. To also run the project's `all-MiniLM-L6-v2` embedding model locally on CPU, install `sentence-transformers` and run `python evaluation/recall.py --semantic`. The first semantic run downloads the free model into an ignored project cache unless `HF_HOME` is already set; it does not call a paid model API. After downloading, add `--offline` to avoid network requests. Use `--diagnose --offline` to compare several distance cutoffs and query inputs. Each result lists retrieved event IDs and their text. See [the recorded run](evaluation/RESULTS.md) for the setup and limitations. The fixture tests retrieval only, not generated answers or full-game performance.

An experimental free local generator can be checked with `python evaluation/local_model_probe.py` after installing `torch` and `transformers`; add `--offline` after its first model download. The separate `evaluation/local_game_smoke.py` tries one game turn with a local generator, local classifier, and Chroma. These are experiments, not a local gameplay mode; see [the recorded run](evaluation/RESULTS.md) for the setup and quality limitations.

**[Browse the Test Results Directory](./test_results/)**

### Key Files in the Directory

Here is a guide to the most important files found inside `test_results/`:

-   **`test_results.log`**
    -   **What it is:** A log generated locally when `automated_tester.py` is run; it is not included in this snapshot.
    -   **What it shows:** LLM-based pass/fail judgments and explanations, which should be checked independently.

-   **`terminal_text.txt`**
    -   **What it is:** A historical terminal excerpt from an automated test run.
    -   **What it shows:** Examples of the tester's setup, gameplay steps, and reported outcomes.

-   **`short_term_test_summary.txt`** and **`long_term_test_summary.txt`**
    -   **What they are:** These files are snapshots of the game's master recursive summary, captured at the end of the short-term and long-term automated tests, respectively.
    -   **What they show:** These documents demonstrate the **evolution of the long-term narrative memory**. The `short_term_test_summary.txt` file shows the recursive summary after a brief (~5 turn) adventure, while the `long_term_test_summary.txt` file shows how that summary has grown and integrated nearly 30 turns of gameplay. By comparing them, you can see how the system recursively condenses and retains the overarching plot over time.
      
-   **`logs/` (sub-directory)**
    -   **What it is:** A placeholder for module logs; the historical log files are not included in this snapshot.

---

## System Overview

This project is an intelligent narrative system that combines creativity with consistency, designed to emulate a human Dungeon Master.

---

## Core Features

### Hybrid Memory System
Combines recent conversation (**Working Memory**) and stored events (**Persistent Memory**) to provide context for the next turn. Retrieval and summaries can still miss details.

### Summarized Working Memory
Uses an LLM to summarize the most recent turns (the default window is five).

### RAG-Powered Persistent Memory
A **Retrieval-Augmented Generation (RAG)** system using **ChromaDB** stores extracted events and retrieves relevant candidates from the adventure's history.

### Dynamic NPC Memory (Bonus Feature)
Characters (NPCs) have their own dedicated memory, allowing them to recall prior interactions and evolve accordingly. This is powered by an **LLM-based entity resolution system**.

### Automated Quest Log (Bonus Feature)
The system dynamically analyzes the narrative to identify, track, and reference player quests.

### Multi-Provider LLM Core
Uses different model APIs for different tasks:

- **Groq API:** Gameplay generation, safety checks, and structured data extraction.
- **Google Gemini API:** Recursive narrative summarization.

### Content Safety
Uses a guard model to check player input and generated output. A model-based check can make mistakes and is not a guarantee of safety.

### Save/Load System
The game saves state after turns and when the player quits to the main menu, and can load a saved adventure later.

### Automated QA Suite
Includes an `automated_tester.py` script that uses an LLM-powered "Test Conductor" to automatically validate the AI DM's memory and features against the project's evaluation criteria.

---

## Technology Stack

- **Backend:** Python (offline tests run locally with Python 3.11)
- **LLM APIs:** Groq, Google AI (Gemini)  
- **Vector Database:** ChromaDB  
- **Embeddings:** sentence-transformers  
- **Data Handling:** pandas  

---

## Project Structure

```
.
├── core/
│   ├── game_loop.py
│   └── prompt_manager.py
├── llm/
│   ├── google_client.py
│   ├── groq_client.py
│   └── llm_interface.py
├── memory/
│   ├── memory_manager.py
│   ├── persistent_memory.py
│   └── working_memory.py
├── saves/
│   └── .gitkeep
├── .gitignore
├── main.py
├── README.md
├── requirements.txt
└── automated_tester.py
```

---

## Setup Guide

Follow these steps to get the project running on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/samirraj1512/AI_Mirage.git
cd AI_Mirage
```

### 2. Create and Activate a Virtual Environment

```bash
# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

Install all the required Python libraries from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

You need to provide your API keys for the LLM services.  
Create a file named `.env` in the root directory and add your keys:

```ini
GROQ_API_KEY="your_groq_api_key_here"
GOOGLE_API_KEY="your_google_api_key_here"
GOOGLE_API_KEY2="your_second_google_api_key_here"
```

---

## Usage Instructions

The project has two main entry points: one for playing the game and one for running the automated tests.

### To Play the Game (Interactive Mode)

Run the `main.py` script.  
This will launch the game with a main menu where you can start a new adventure or load a saved one.

```bash
python main.py
```

### To Run the Automated Tester

Run the `automated_tester.py` script.  
This will execute the full suite of automated tests for short-term, long-term, NPC, and quest memory.  
The results will be saved to `test_results.log`. This tester calls external model APIs; provider charges or rate limits may apply. Model availability and provider configuration should be checked before running it.

```bash
python automated_tester.py
```

---
