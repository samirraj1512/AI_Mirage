"""Try a free local model on a narrative prompt and the game's turn safety gate.

This is a feasibility probe, not a local gameplay mode. The memory and provider
dependencies are stubbed, and the game will not advance beyond the guard check.
"""
import argparse
import logging
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL = 'HuggingFaceTB/SmolLM2-360M-Instruct'
REVISION = 'a10cc1512eabd3dde888204e902eca88bddb4951'


def module_with(name, **values):
    module = types.ModuleType(name)
    for key, value in values.items():
        setattr(module, key, value)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    model.eval()

    class LocalClient:
        last_response = None

        def generate(self, prompt, system_prompt='', model=None):
            messages = [{'role': 'user', 'content': prompt}]
            inputs = tokenizer.apply_chat_template(messages, return_tensors='pt', add_generation_prompt=True)
            with torch.inference_mode():
                generated = local_model.generate(
                    **inputs, max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                )
            self.last_response = tokenizer.decode(
                generated[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True,
            )
            return self.last_response

    local_model = model
    client = LocalClient()
    print('Narrative sample:')
    print(client.generate('You are a dungeon master. In two sentences, respond to the player: I enter the quiet tavern.'))

    stubs = {
        'memory.memory_manager': module_with('memory.memory_manager', MemoryManager=object),
        'llm.groq_client': module_with('llm.groq_client', GroqClient=object),
        'llm.google_client': module_with('llm.google_client', GoogleClient=object),
        'dotenv': module_with('dotenv', load_dotenv=lambda: None),
    }
    with patch.dict(sys.modules, stubs):
        from core.game_loop import GameLoop

    class UnavailableMemory:
        def get_context_for_prompt(self, _):
            raise RuntimeError('Probe stopped after the safety gate; full memory was not initialized.')

    game = GameLoop.__new__(GameLoop)
    game.groq_llm = client
    game.logger = logging.getLogger('local_model_probe')
    game.memory = UnavailableMemory()
    try:
        outcome = game.process_turn('I enter the quiet tavern.')
    except RuntimeError as error:
        outcome = str(error)
    print('\nGuard response:')
    print(client.last_response)
    print('\nTurn outcome:')
    print(outcome)


if __name__ == '__main__':
    main()
