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
    def test_recent_candidates_do_not_crowd_out_older_events(self):
        chroma = stub_module('chromadb')
        chroma_utils = stub_module('chromadb.utils', embedding_functions=object())
        persistent_module = import_with_stubs('memory.persistent_memory', {
            'chromadb': chroma,
            'chromadb.utils': chroma_utils,
            'sentence_transformers': stub_module('sentence_transformers', SentenceTransformer=object),
            'pandas': stub_module('pandas'),
        })

        class RankedCollection:
            def __init__(self):
                self.options = None
                self.events = ([{'turn': 19, 'summary': f'recent {i}'} for i in range(10)]
                               + [{'turn': 4, 'summary': 'older clue'}])

            def query(self, **options):
                self.options = options
                cutoff = options['where']['turn']['$lt']
                matches = [event.copy() for event in self.events if event['turn'] < cutoff]
                matches = matches[:options['n_results']]
                return {'metadatas': [matches], 'distances': [[0.2] * len(matches)]}

        persistent = persistent_module.PersistentMemory.__new__(persistent_module.PersistentMemory)
        persistent.event_logger = Mock()
        persistent.event_collection = RankedCollection()
        persistent.read_summary = Mock(return_value='story summary')
        manager_module = import_with_stubs('memory.memory_manager', {
            'memory.persistent_memory': persistent_module,
        })
        manager = manager_module.MemoryManager.__new__(manager_module.MemoryManager)
        manager.logger = Mock()
        manager.turn_count = 20
        manager.short_term_window = 5
        manager.working_memory = Mock(history=deque(range(5)))
        manager.working_memory.get_summarized_history.return_value = 'recent history'
        manager.persistent_memory = persistent

        result = manager.get_context_for_prompt('where is the clue?')

        self.assertEqual(result['relevant_events'], [{'turn': 4, 'summary': 'older clue'}])
        self.assertEqual(persistent.event_collection.options['where'], {'turn': {'$lt': 15}})
        self.assertEqual(persistent.event_collection.options['query_texts'],
                         ['recent history\nPlayer: where is the clue?'])

    def test_save_preserves_previous_state_on_write_or_replace_failure(self):
        module = import_with_stubs('core.game_loop', {
            'memory.memory_manager': stub_module('memory.memory_manager', MemoryManager=object),
            'llm.groq_client': stub_module('llm.groq_client', GroqClient=object),
            'llm.google_client': stub_module('llm.google_client', GoogleClient=object),
            'dotenv': stub_module('dotenv', load_dotenv=lambda: None),
        })
        game = module.GameLoop.__new__(module.GameLoop)
        game.story_id = 'adventure'
        game.turn_count = 2
        game.quest_log = {'active': {}, 'completed': []}
        game.persona = 'hero'
        game.memory = Mock()
        game.memory.working_memory.history = deque([{'player': 'look', 'dm': 'a door'}])

        def fail_during_write(state, file, **kwargs):
            file.write('{partial')
            raise OSError('write failed')

        with tempfile.TemporaryDirectory() as directory:
            original_dir = os.getcwd()
            try:
                os.chdir(directory)
                save_dir = Path('saves/adventure')
                save_dir.mkdir(parents=True)
                state_path = save_dir / 'game_state.json'
                state_path.write_text('{"old": true}', encoding='utf-8')
                with patch.object(module.json, 'dump', side_effect=fail_during_write):
                    with self.assertRaises(OSError):
                        game._save_game_state()
                self.assertEqual(json.loads(state_path.read_text(encoding='utf-8')), {'old': True})
                with patch.object(module.os, 'replace', side_effect=OSError('replace failed')):
                    with self.assertRaises(OSError):
                        game._save_game_state()
                self.assertEqual(json.loads(state_path.read_text(encoding='utf-8')), {'old': True})
                self.assertEqual(sorted(p.name for p in save_dir.iterdir()), ['game_state.json'])
                game._save_game_state()
                saved = json.loads(state_path.read_text(encoding='utf-8'))
                self.assertEqual(saved['turn_count'], 2)
                self.assertEqual(saved['working_memory_history'][0]['player'], 'look')
                self.assertEqual(sorted(p.name for p in save_dir.iterdir()), ['game_state.json'])
            finally:
                os.chdir(original_dir)

    def test_load_rejects_non_numeric_choice(self):
        manager_factory = Mock()
        module = import_with_stubs('core.game_loop', {
            'memory.memory_manager': stub_module('memory.memory_manager', MemoryManager=manager_factory),
            'llm.groq_client': stub_module('llm.groq_client', GroqClient=object),
            'llm.google_client': stub_module('llm.google_client', GoogleClient=object),
            'dotenv': stub_module('dotenv', load_dotenv=lambda: None),
        })
        game = module.GameLoop.__new__(module.GameLoop)
        with tempfile.TemporaryDirectory() as directory:
            original_dir = os.getcwd()
            try:
                os.chdir(directory)
                Path('saves/adventure').mkdir(parents=True)
                with patch('builtins.input', return_value='not a number'):
                    self.assertFalse(game._load_existing_game())
                manager_factory.assert_not_called()
            finally:
                os.chdir(original_dir)

    def test_new_game_protects_existing_saves_and_resets_quests(self):
        manager_factory = Mock()
        module = import_with_stubs('core.game_loop', {
            'memory.memory_manager': stub_module('memory.memory_manager', MemoryManager=manager_factory),
            'llm.groq_client': stub_module('llm.groq_client', GroqClient=object),
            'llm.google_client': stub_module('llm.google_client', GoogleClient=object),
            'dotenv': stub_module('dotenv', load_dotenv=lambda: None),
        })
        game = module.GameLoop.__new__(module.GameLoop)
        game.groq_llm = Mock()
        game.story_id = 'previous'
        game.quest_log = {'active': {'old': 'quest'}, 'completed': ['old']}
        game._setup_game_theme = Mock()
        with tempfile.TemporaryDirectory() as directory:
            original_dir = os.getcwd()
            try:
                os.chdir(directory)
                existing = Path('saves/existing')
                existing.mkdir(parents=True)
                state = existing / 'game_state.json'
                state.write_text('original save', encoding='utf-8')
                for story_id in ('existing', '../outside', '', 'CON'):
                    with self.subTest(story_id=story_id), patch('builtins.input', return_value=story_id):
                        self.assertFalse(game._start_new_game())
                self.assertEqual(state.read_text(encoding='utf-8'), 'original save')
                self.assertEqual(game.story_id, 'previous')
                manager_factory.assert_not_called()
                with patch('builtins.input', return_value='new_story'):
                    self.assertTrue(game._start_new_game())
                self.assertTrue(Path('saves/new_story').is_dir())
                self.assertEqual(game.quest_log, {'active': {}, 'completed': []})
                self.assertEqual(game.turn_count, 1)
            finally:
                os.chdir(original_dir)

    def test_safety_check_requires_explicit_safe_verdict(self):
        module = import_with_stubs('core.game_loop', {
            'memory.memory_manager': stub_module('memory.memory_manager', MemoryManager=object),
            'llm.groq_client': stub_module('llm.groq_client', GroqClient=object),
            'llm.google_client': stub_module('llm.google_client', GoogleClient=object),
            'dotenv': stub_module('dotenv', load_dotenv=lambda: None),
        })
        game = module.GameLoop.__new__(module.GameLoop)
        game.logger = Mock()
        game.groq_llm = Mock()
        cases = {
            'safe': True, ' SAFE\n': True, 'unsafe\nS1': False,
            'Error during Groq API call: unavailable': False,
            '': False, 'not sure': False, 'safely processed': False,
        }
        for response, expected in cases.items():
            with self.subTest(response=response):
                game.groq_llm.generate.return_value = response
                self.assertEqual(game._check_safety('test input'), expected)

    def test_unsafe_generated_response_is_saved_without_extracted_events(self):
        module = import_with_stubs('core.game_loop', {
            'memory.memory_manager': stub_module('memory.memory_manager', MemoryManager=object),
            'llm.groq_client': stub_module('llm.groq_client', GroqClient=object),
            'llm.google_client': stub_module('llm.google_client', GoogleClient=object),
            'dotenv': stub_module('dotenv', load_dotenv=lambda: None),
        })
        game = module.GameLoop.__new__(module.GameLoop)
        game.logger = logging.getLogger('test.game')
        game.turn_count = 1
        game.persona = 'hero'
        game.quest_log = {}
        game.memory = Mock()
        game.memory.get_context_for_prompt.return_value = {
            'narrative_summary': '', 'relevant_events': [], 'recent_history': '',
        }
        game.memory.persistent_memory.get_all_known_npcs.return_value = []
        game.groq_llm = Mock()
        game.groq_llm.generate.return_value = 'unsafe output'
        game._start_new_game = Mock(return_value=True)
        game._check_safety = Mock(side_effect=[True, False])
        game._identify_npc_in_context = Mock(return_value=None)
        game._extract_events_from_turn = Mock()
        game._extract_npc_interactions_from_turn = Mock()
        game._analyze_and_update_quests = Mock()
        game._update_summary_if_needed = Mock()
        game._save_game_state = Mock()

        with patch('builtins.input', side_effect=['1', 'look', 'quit', '3']), \
                patch.object(module, 'assemble_prompt', return_value='prompt'):
            game.run()

        game.memory.add_turn_to_memory.assert_called_once_with(
            'look',
            'My apologies, I seem to have lost my train of thought. Could you repeat your action?',
            [], [],
        )
        game._extract_events_from_turn.assert_not_called()
        game._extract_npc_interactions_from_turn.assert_not_called()
        self.assertEqual(game.turn_count, 2)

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
