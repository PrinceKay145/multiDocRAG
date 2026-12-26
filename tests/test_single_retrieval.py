"""Offline CLI regression: the displayed and logged sources must be the prompt's."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


class SourceTest(unittest.TestCase):
    def test_one_search_for_prompt_display_and_log(self):
        docs = [
            Document(page_content="50 seats", metadata={"source": "A.pdf", "page": 1}),
            Document(page_content="80 seats", metadata={"source": "B.pdf", "page": 2}),
        ]
        # A second search would return a different ranking.
        search = Mock(side_effect=[[docs[0]], [docs[1]]])
        store = Mock()
        store.as_retriever.return_value = RunnableLambda(search)
        prompts = []

        def answer(prompt):
            prompts.append(prompt.to_string())
            return "50 seats"

        fake_imports = {
            "langchain_community.document_loaders": SimpleNamespace(PyPDFLoader=None),
            "langchain_community.vectorstores.pgembedding": SimpleNamespace(
                EmbeddingStore=None
            ),
            "langchain_text_splitters": SimpleNamespace(
                RecursiveCharacterTextSplitter=None
            ),
            "langchain_huggingface": SimpleNamespace(HuggingFaceEmbeddings=Mock()),
            "langchain_community.vectorstores": SimpleNamespace(
                Chroma=Mock(return_value=store)
            ),
            "langchain_ollama": SimpleNamespace(
                ChatOllama=lambda **kw: RunnableLambda(answer)
            ),
        }
        output = io.StringIO()
        with patch.dict(sys.modules, fake_imports):
            # A cached CLI module could keep live provider bindings.
            sys.modules.pop("multiDocRAG", None)
            import multiDocRAG as cli

            with (
                patch.object(cli, "log_query") as log,
                patch.object(
                    sys, "argv", ["multiDocRAG.py", "--db-path", ".", "-k", "1"]
                ),
                patch("builtins.input", side_effect=["Kite quota", "exit"]),
                redirect_stdout(output),
            ):
                cli.main()

        embedder = fake_imports["langchain_huggingface"].HuggingFaceEmbeddings
        embedder.assert_called_once()
        chroma = fake_imports["langchain_community.vectorstores"].Chroma
        self.assertIs(chroma.call_args.kwargs["embedding_function"], embedder.return_value)
        store.as_retriever.assert_called_once_with(search_kwargs={"k": 1})
        search.assert_called_once_with("Kite quota")
        self.assertIn("[Source: A.pdf, Page: 1]\n50 seats", prompts[0])
        self.assertIn("Kite quota", prompts[0])
        self.assertIn("A.pdf (Page 1)", output.getvalue())
        self.assertNotIn("B.pdf", output.getvalue())
        log.assert_called_once_with(
            "Kite quota",
            "50 seats",
            [{"filename": "A.pdf", "page": 1, "snippet": "50 seats..."}],
            "query_history.jsonl",
        )
