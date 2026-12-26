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

    def test_rebuild_retires_old_ids_only_after_the_last_write(self):
        self.store.get.return_value = {"ids": [f"old-{i}" for i in range(512)] + ["stale"]}
        create_vector_store(self.chunks, object(), rebuild=True)
        self.store.get.assert_called_once_with(include=[])
        self.assertEqual(
            [c[0] for c in self.store.method_calls],
            ["get", "add_documents", "add_documents", "add_documents", "delete", "delete"],
        )
        self.assertEqual(
            [i for c in self.store.delete.call_args_list for i in c.kwargs["ids"]],
            self.store.get.return_value["ids"],
        )

    def test_failed_rebuild_preserves_old_ids(self):
        self.store.get.return_value = {"ids": ["previous"]}
        self.store.add_documents.side_effect = [None, RuntimeError("failed")]
        with self.assertRaisesRegex(RuntimeError, "failed"):
            create_vector_store(self.chunks, object(), rebuild=True)
        for deletion in self.store.delete.call_args_list:
            self.assertNotIn("previous", deletion.kwargs["ids"])

    def test_unreadable_pdf_aborts_rebuild(self):
        from multiDocRAG import load_documents

        loader = Mock()
        loader.return_value.load.side_effect = OSError("unreadable")
        provider = SimpleNamespace(PyPDFLoader=loader)
        with (
            patch.dict(sys.modules, {"langchain_community.document_loaders": provider}),
            patch("os.listdir", return_value=["unreadable.PDF"]),
            self.assertRaisesRegex(RuntimeError, "unreadable.PDF"),
        ):
            load_documents(".", strict=True)
