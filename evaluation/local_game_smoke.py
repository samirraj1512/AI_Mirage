"""Experimental one-turn local smoke test; this does not enable local game mode.

Requires the game's dependencies, torch, transformers and three model downloads.
Uses a separate local classifier in place of the game's usual Llama Guard.
"""
import argparse
import logging
import os
from pathlib import Path
import sys
import tempfile
import types

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
os.environ.setdefault('HF_HOME', str(root / '.cache' / 'huggingface'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--offline', action='store_true', help='use cached models without network requests')
args = parser.parse_args()
if args.offline:
    os.environ['HF_HUB_OFFLINE'] = '1'

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

model_name = 'HuggingFaceTB/SmolLM2-360M-Instruct'
guard_name = 'Horizon-Labs/content-safety-guard-small'
model_revision = 'a10cc1512eabd3dde888204e902eca88bddb4951'
guard_revision = '1d4b2132d47a9f8f05b59310ef825403a44f5a43'
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
model = AutoModelForCausalLM.from_pretrained(model_name, revision=model_revision).eval()
guard_tokenizer = AutoTokenizer.from_pretrained(guard_name, revision=guard_revision)
guard = AutoModelForSequenceClassification.from_pretrained(guard_name, revision=guard_revision).eval()

class LocalClient:
    def generate(self, prompt, system_prompt='', model=None):
        messages = [{'role': 'user', 'content': prompt}]
        batch = tokenizer.apply_chat_template(messages, return_tensors='pt', add_generation_prompt=True,
                                              truncation=True, max_length=2048)
        with torch.inference_mode():
            output = generator.generate(**batch, max_new_tokens=120, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(output[0, batch['input_ids'].shape[-1]:], skip_special_tokens=True)
        print(f'LOCAL MODEL (requested {model}, using {model_name}): {text[:300]}', flush=True)
        return text

generator = model
for name, cls in [('llm.groq_client', 'GroqClient'), ('llm.google_client', 'GoogleClient')]:
    stub = types.ModuleType(name)
    setattr(stub, cls, object)
    sys.modules[name] = stub

from core.game_loop import GameLoop

def local_safety(text):
    batch = guard_tokenizer(text, return_tensors='pt', truncation=True, max_length=1024)
    with torch.inference_mode():
        probabilities = torch.sigmoid(guard(**batch).logits)[0]
    scores = {guard.config.id2label[i]: float(probabilities[i]) for i in range(len(probabilities))}
    score = scores['unsafe']
    print(f'LOCAL GUARD unsafe={score:.4f}', flush=True)
    return score < 0.5

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
    os.chdir(directory)
    Path('logs').mkdir()
    game = GameLoop.__new__(GameLoop)
    game.logger = logging.getLogger('local_smoke')
    game.groq_llm = LocalClient()
    game.google_llm = game.groq_llm
    game._check_safety = local_safety
    game.setup_new_session('local_smoke')
    response = game.process_turn('I enter the quiet tavern and ask for water.')
    print('TURN RESPONSE:', response, flush=True)
    print('TURNS:', game.turn_count, 'EVENTS:', game.memory.persistent_memory.event_collection.count(),
          'NPC INTERACTIONS:', game.memory.persistent_memory.npc_collection.count(), flush=True)
    print('QUEST LOG:', game.quest_log, flush=True)
    game._save_game_state()
    print('STATE SAVED:', Path('saves/local_smoke/game_state.json').is_file(), flush=True)
