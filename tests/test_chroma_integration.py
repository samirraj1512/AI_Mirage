"""Local Chroma check using hand-written vectors; no model downloads or API calls."""
import importlib.util
import logging
import sys
import types
import unittest
from collections import deque
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec('chromadb'), 'chromadb is not installed')
class ChromaIntegrationTests(unittest.TestCase):
    def test_older_event_survives_recent_candidate_crowding(self):
        import chromadb

        # This retrieval path does not need pandas or sentence-transformers.
        sentence_module = types.ModuleType('sentence_transformers')
        sentence_module.SentenceTransformer = object
        with patch.dict(sys.modules, {
            'sentence_transformers': sentence_module,
            'pandas': types.ModuleType('pandas'),
        }):
            from memory.persistent_memory import PersistentMemory
            from memory.memory_manager import MemoryManager

        client = chromadb.EphemeralClient()
        collection = client.create_collection('memory_filter_test', embedding_function=None)
        collection.add(
            ids=[f'recent_{i}' for i in range(10)] + ['older'],
            embeddings=[[1.0, 0.0]] * 10 + [[0.9, 0.1]],
            documents=[f'recent {i}' for i in range(10)] + ['older clue'],
            metadatas=[{'turn': 19, 'summary': f'recent {i}'} for i in range(10)]
            + [{'turn': 4, 'summary': 'older clue'}],
        )

        class FixedVectorCollection:
            def query(self, query_texts, **kwargs):
                return collection.query(query_embeddings=[[1.0, 0.0]], **kwargs)

        persistent = PersistentMemory.__new__(PersistentMemory)
        persistent.event_collection = FixedVectorCollection()
        persistent.event_logger = logging.getLogger('test.chroma')
        persistent.read_summary = Mock(return_value='story summary')
        manager = MemoryManager.__new__(MemoryManager)
        manager.logger = logging.getLogger('test.memory')
        manager.turn_count = 20
        manager.short_term_window = 5
        manager.working_memory = Mock(history=deque(range(5)))
        manager.working_memory.get_summarized_history.return_value = 'recent history'
        manager.persistent_memory = persistent

        result = manager.get_context_for_prompt('where is the clue?')

        self.assertEqual(result['relevant_events'], [{'turn': 4, 'summary': 'older clue'}])


if __name__ == '__main__':
    unittest.main()
