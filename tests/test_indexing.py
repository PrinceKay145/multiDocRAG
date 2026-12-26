import sys
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from langchain_core.documents import Document

from multiDocRAG import SNAPSHOTS, _active, create_vector_store


class IndexTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)
        self.chroma = Mock(return_value=MagicMock())
        self.store = self.chroma.return_value
        providers = {
            "langchain_community.vectorstores": SimpleNamespace(Chroma=self.chroma)
        }
        imports = patch.dict(sys.modules, providers)
        imports.start()
        self.addCleanup(imports.stop)
        self.chunks = [
            Document(page_content=str(i), metadata={"page": i}) for i in range(1025)
        ]

    def test_batches_preserve_order_metadata_and_tail(self):
        embedder = object()
        self.store.__len__.side_effect = [0, len(self.chunks)]
        store = create_vector_store(iter(self.chunks), embedder, self.db, model="offline")
        self.assertIs(store, self.store)
        self.chroma.assert_called_once()
        config = self.chroma.call_args.kwargs
        self.assertIs(config["embedding_function"], embedder)
        self.assertEqual(Path(config["persist_directory"]), self.db / SNAPSHOTS)
        self.assertRegex(config["collection_name"], r"^rag_[0-9a-f]{64}$")
        writes = store.add_documents.call_args_list
        self.assertEqual([len(w.args[0]) for w in writes], [512, 512, 1])
        self.assertEqual([d for w in writes for d in w.args[0]], self.chunks)
        ids = [i for w in writes for i in w.kwargs["ids"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), len(self.chunks))
        store.delete.assert_not_called()

    def test_failed_second_batch_never_deletes_or_publishes(self):
        self.store.add_documents.side_effect = [None, RuntimeError("embedding failed")]
        with self.assertRaisesRegex(RuntimeError, "embedding failed"):
            create_vector_store(self.chunks, object(), self.db, model="offline")
        writes = self.store.add_documents.call_args_list
        self.assertEqual(len(writes), 2)
        self.store.delete.assert_not_called()
        self.assertIsNone(_active(self.db / SNAPSHOTS))

    def test_empty_input_does_not_open_database(self):
        with self.assertRaisesRegex(ValueError, "No text chunks"):
            create_vector_store([], object(), self.db, model="offline")
        self.chroma.assert_not_called()
