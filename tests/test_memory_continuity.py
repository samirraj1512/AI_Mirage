"""Offline regression tests for memory boundaries and save restoration."""
import importlib
import json
import logging
import os
import sys
import tempfile
import types
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import Mock, patch


def import_with_stubs(module_name, stubs):
    with patch.dict(sys.modules, stubs):
        sys.modules.pop(module_name, None)
        return importlib.import_module(module_name)


def stub_module(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class MemoryContinuityTests(unittest.TestCase):
    def test_long_term_excludes_all_turns_still_in_recent_window(self):
        module = import_with_stubs('memory.memory_manager', {
            'memory.persistent_memory': stub_module('memory.persistent_memory', PersistentMemory=object),
        })
        manager = module.MemoryManager.__new__(module.MemoryManager)
        manager.logger = logging.getLogger('test.memory')
        manager.turn_count = 6
        manager.short_term_window = 5
        manager.working_memory = Mock(history=deque(range(5)))
        manager.working_memory.get_summarized_history.return_value = 'recent history'
        manager.persistent_memory = Mock()
        manager.persistent_memory.retrieve_relevant_events.return_value = [
            {'turn': 1, 'summary': 'first turn'},
        ]

        self.assertEqual(manager.get_context_for_prompt('question')['relevant_events'], [])
        manager.turn_count = 7
        self.assertEqual(manager.get_context_for_prompt('question')['relevant_events'], [
            {'turn': 1, 'summary': 'first turn'},
        ])

    def test_load_restores_memory_turn_counter_and_history(self):
        fake_memory = Mock()
        fake_memory.working_memory.history = deque(maxlen=5)
        module = import_with_stubs('core.game_loop', {
            'memory.memory_manager': stub_module('memory.memory_manager', MemoryManager=Mock(return_value=fake_memory)),
            'llm.groq_client': stub_module('llm.groq_client', GroqClient=object),
            'llm.google_client': stub_module('llm.google_client', GoogleClient=object),
            'dotenv': stub_module('dotenv', load_dotenv=lambda: None),
        })
        game = module.GameLoop.__new__(module.GameLoop)
        game.groq_llm = Mock()
        with tempfile.TemporaryDirectory() as directory:
            original_dir = os.getcwd()
            try:
                os.chdir(directory)
                save = Path('saves/adventure')
                save.mkdir(parents=True)
                (save / 'game_state.json').write_text(json.dumps({
                    'turn_count': 12, 'quest_log': {}, 'persona': 'hero',
                    'working_memory_history': [{'player': 'look', 'dm': 'a door'}],
                }), encoding='utf-8')
                with patch('builtins.input', return_value='1'):
                    self.assertTrue(game._load_existing_game())
            finally:
                os.chdir(original_dir)
        self.assertEqual(game.turn_count, 12)
        self.assertEqual(game.memory.turn_count, 12)
        self.assertEqual(list(game.memory.working_memory.history), [{'player': 'look', 'dm': 'a door'}])


if __name__ == '__main__':
    unittest.main()
