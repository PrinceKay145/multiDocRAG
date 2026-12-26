import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from multiDocRAG import create_vector_store


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.chroma = Mock()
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
        store = create_vector_store(iter(self.chunks), embedder, "synthetic")
        self.assertIs(store, self.store)
        self.chroma.assert_called_once_with(
            embedding_function=embedder,
            persist_directory="synthetic",
            collection_name="rag_docs",
        )
        writes = store.add_documents.call_args_list
        self.assertEqual([len(w.args[0]) for w in writes], [512, 512, 1])
        self.assertEqual([d for w in writes for d in w.args[0]], self.chunks)
        ids = [i for w in writes for i in w.kwargs["ids"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), len(self.chunks))
        store.delete.assert_not_called()

    def test_failed_second_batch_only_removes_attempted_ids(self):
        self.store.add_documents.side_effect = [None, RuntimeError("embedding failed")]
        with self.assertRaisesRegex(RuntimeError, "embedding failed"):
            create_vector_store(self.chunks, object())
        writes = self.store.add_documents.call_args_list
        self.assertEqual(len(writes), 2)
        self.assertEqual(
            [c.kwargs["ids"] for c in self.store.delete.call_args_list],
            [c.kwargs["ids"] for c in writes],
        )

    def test_empty_input_does_not_open_database(self):
        with self.assertRaisesRegex(ValueError, "No text chunks"):
            create_vector_store([], object())
        self.chroma.assert_not_called()
