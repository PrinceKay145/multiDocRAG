"""Offline CLI regression: the displayed and logged sources must be the prompt's."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import multiDocRAG as cli


class SourceTest(unittest.TestCase):
    def test_help_without_site_packages(self):
        script = Path(cli.__file__)
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(script), "--help"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--embedding-model", result.stdout)
        self.assertIn("--top-k", result.stdout)

    def test_one_shot_positional_arguments(self):
        store = Mock()
        store.as_retriever.return_value = RunnableLambda(lambda query: [])
        chat = Mock(return_value=RunnableLambda(lambda prompt: "No matches"))
        with patch.dict(sys.modules, {"langchain_ollama": SimpleNamespace(ChatOllama=chat)}):
            result = cli.query_rag_system("Kite quota", store, 5, "local")
        chat.assert_called_once_with(model="local")
        store.as_retriever.assert_called_once_with(search_kwargs={"k": 5})
        self.assertEqual(result, {"answer": "No matches", "sources": []})

    def test_one_search_for_prompt_display_and_log(self):
        docs = [
            Document(page_content="50 seats", metadata={"source": "A.pdf", "page": 1}),
            Document(page_content="80 seats", metadata={"source": "B.pdf", "page": 2}),
        ]
        questions = ["Kite quota", "Sail quota"]
        search = Mock(side_effect=[[docs[0]], [docs[1]]])
        store = MagicMock()
        store.__len__.return_value = 2
        store.as_retriever.return_value = RunnableLambda(search)
        prompts = []

        def answer(prompt):
            prompts.append(prompt.to_string())
            return f"Response {len(prompts)}"

        chat = Mock(return_value=RunnableLambda(answer))

        def inputs():
            chat.assert_not_called()
            store.as_retriever.assert_not_called()
            yield from questions
            yield "exit"

        fake_imports = {
            "langchain_huggingface": SimpleNamespace(HuggingFaceEmbeddings=Mock()),
            "langchain_community.vectorstores": SimpleNamespace(
                Chroma=Mock(return_value=store)
            ),
            "langchain_ollama": SimpleNamespace(ChatOllama=chat),
        }
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as db, patch.dict(sys.modules, fake_imports):
            (Path(db) / "chroma.sqlite3").touch()
            with (
                patch.object(cli, "log_query") as log,
                patch.object(
                    sys, "argv", ["multiDocRAG.py", "--db-path", db, "-k", "1"]
                ),
                patch("builtins.input", side_effect=inputs()),
                redirect_stdout(output),
            ):
                cli.main()

        embedder = fake_imports["langchain_huggingface"].HuggingFaceEmbeddings
        embedder.assert_called_once()
        chroma = fake_imports["langchain_community.vectorstores"].Chroma
        self.assertIs(chroma.call_args.kwargs["embedding_function"], embedder.return_value)
        store.as_retriever.assert_called_once_with(search_kwargs={"k": 1})
        chat.assert_called_once_with(model="llama3")
        self.assertEqual(search.call_args_list, [call(q) for q in questions])
        frames = output.getvalue().split("Thinking...")[1:]
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(log.call_count, 2)
        for i, doc in enumerate(docs):
            name, page = doc.metadata["source"], doc.metadata["page"]
            source = {"filename": name, "page": page, "snippet": doc.page_content + "..."}
            self.assertIn(f"[Source: {name}, Page: {page}]\n{doc.page_content}", prompts[i])
            self.assertIn(questions[i], prompts[i])
            self.assertIn(f"{name} (Page {page})", frames[i])
            self.assertNotIn(docs[1 - i].metadata["source"], frames[i])
            self.assertNotIn(docs[1 - i].metadata["source"], prompts[i])
            self.assertEqual(
                log.call_args_list[i],
                call(questions[i], f"Response {i + 1}", [source], "query_history.jsonl"),
            )
