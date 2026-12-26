"""Real local PDF, Chroma and JSONL I/O with deterministic offline providers."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from langchain_community.vectorstores import Chroma
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import multiDocRAG as cli


def write_pdf(path, text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 80 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = stream
    writer.write(str(path))


class SyntheticEmbeddings(Embeddings):
    def __init__(self):
        self.queries = []
        self.indexed = 0

    def embed_documents(self, texts):
        self.indexed += len(texts)
        return [[1.0, 0.0] if "Kite" in t else [0.0, 1.0] for t in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0] if "Kite" in text else [0.0, 1.0]


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "db"
        self.docs = self.root / "docs"
        self.docs.mkdir()
        self.log = self.root / "answers.jsonl"
        self.marker = self.db / cli.SNAPSHOTS / "active.json"
        self.embed = SyntheticEmbeddings()

    def build(self, chunks):
        return cli.create_vector_store(chunks, self.embed, self.db, model="synthetic")

    def reopen(self):
        return cli.open_vector_store(self.db, self.embed, "synthetic")

    def test_rebuild_reopen_and_ordered_evidence(self):
        write_pdf(self.docs / "A.pdf", "Kite 50")
        write_pdf(self.docs / "B.PDF", "Sail 80")
        argv = ["cli", "--docs", str(self.docs), "--db-path", str(self.db),
                "--embedding-model", "synthetic", "-k", "2", "--log-file", str(self.log)]
        prompts = []

        def answer(prompt):
            context = prompt.to_string().split("Context:\n        ")[1].split("\n\n        Question:")[0]
            prompts.append(context)
            return "Result " + context.splitlines()[1]

        def run(questions, rebuild):
            out = io.StringIO()
            with (
                patch.object(cli, "create_embeddings", return_value=self.embed),
                patch("langchain_ollama.ChatOllama", return_value=RunnableLambda(answer)) as chat,
                patch.object(sys, "argv", argv + (["--rebuild"] if rebuild else [])),
                patch("builtins.input", side_effect=questions + ["exit"]),
                redirect_stdout(out),
            ):
                cli.main()
            self.assertEqual(chat.call_count, int(bool(questions)))
            return out.getvalue().split("Thinking...")[1:]

        run([], True)
        first = self.reopen().get()["ids"]
        self.assertEqual(len(first), 2)
        run([], True)
        self.assertEqual(self.reopen().get()["ids"], first)
        self.assertEqual(self.embed.indexed, 2)
        questions = ["Sail?", "Kite?"]
        frames = run(questions, False)
        self.assertEqual(self.embed.queries, questions)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(len(frames), 2)
        entries = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(entries), 2)
        a, b = ("A.pdf", "Kite 50"), ("B.PDF", "Sail 80")
        for i, order in enumerate(((b, a), (a, b))):
            expected = "Result " + order[0][1]
            self.assertEqual(prompts[i], "\n\n".join(
                f"[Source: {self.docs / name}, Page: 0]\n{text}" for name, text in order
            ))
            self.assertEqual(frames[i].strip().splitlines(), [
                "Answer:", expected, "", "Sources:",
                *[f"  {j}. {name} (Page 0)" for j, (name, _) in enumerate(order, 1)]
            ])
            self.assertTrue(entries[i].pop("timestamp"))
            self.assertEqual(entries[i], {
                "answer": expected, "query": questions[i], "num_sources": 2,
                "sources": [{"filename": name, "page": 0, "snippet": text + "..."}
                            for name, text in order],
            })

        (self.docs / "B.PDF").rename(self.root / "withdrawn.pdf")
        write_pdf(self.docs / "A.pdf", "Kite 75")
        run([], True)
        run([], True)
        self.assertEqual(self.embed.indexed, 3)
        self.assertEqual(self.reopen().get()["documents"], ["Kite 75"])
        self.assertEqual(run(["Kite?"], False)[0].strip().splitlines(), [
            "Answer:", "Result Kite 75", "", "Sources:", "  1. A.pdf (Page 0)"
        ])
        self.assertEqual(prompts[-1], f"[Source: {self.docs / 'A.pdf'}, Page: 0]\nKite 75")
        final = json.loads(self.log.read_text().splitlines()[-1])
        self.assertEqual(final["answer"], "Result Kite 75")
        self.assertEqual(final["sources"], [
            {"filename": "A.pdf", "page": 0, "snippet": "Kite 75..."}
        ])

    def test_failed_later_batch_preserves_snapshot_and_retry_is_idempotent(self):
        self.build([Document(page_content="original")])
        marker = self.marker.read_bytes()
        batch = [Document(page_content=str(i)) for i in range(513)]
        original = self.embed.embed_documents

        def fail_tail(texts):
            if len(texts) == 1:
                raise RuntimeError("fault injection")
            return original(texts)

        with patch.object(self.embed, "embed_documents", side_effect=fail_tail):
            with self.assertRaisesRegex(RuntimeError, "fault injection"):
                self.build(batch)
        self.assertEqual(self.marker.read_bytes(), marker)
        self.assertEqual(self.reopen().get()["documents"], ["original"])
        self.build(batch)
        self.build(batch)
        self.assertCountEqual(self.reopen().get()["documents"], [str(i) for i in range(513)])

    def test_incomplete_input_and_wrong_model_fail_closed(self):
        self.build([Document(page_content="original")])
        marker = self.marker.read_bytes()
        with self.assertRaises(ValueError):
            self.build([])
        (self.docs / "broken.pdf").write_bytes(b"not a pdf")
        with self.assertRaises(RuntimeError):
            cli.load_documents(str(self.docs))
        with self.assertRaises(ValueError):
            cli.open_vector_store(self.db, self.embed, "different")
        self.assertEqual(self.marker.read_bytes(), marker)

    def test_foreign_directory_is_untouched(self):
        self.marker.parent.mkdir(parents=True)
        self.marker.write_text("unrelated")
        with self.assertRaises(ValueError):
            self.build([Document(page_content="new")])
        self.assertEqual(self.marker.read_text(), "unrelated")

    def test_legacy_is_preserved_but_lost_marker_never_reactivates_it(self):
        legacy = Chroma.from_documents(
            documents=[Document(page_content="legacy")],
            embedding=self.embed,
            collection_name="rag_docs",
            persist_directory=str(self.db),
        )
        with patch.object(self.embed, "embed_documents", side_effect=RuntimeError("fail")):
            with self.assertRaisesRegex(RuntimeError, "fail"):
                self.build([Document(page_content="new")])
        self.assertEqual(self.reopen().get()["documents"], ["legacy"])
        self.build([Document(page_content="new")])
        self.assertEqual(self.reopen().get()["documents"], ["new"])
        self.assertEqual(legacy.get()["documents"], ["legacy"])
        self.marker.rename(self.root / "misplaced-marker")
        with self.assertRaisesRegex(ValueError, "Missing snapshot marker"):
            self.reopen()

    def test_failed_publication_preserves_active_snapshot(self):
        self.build([Document(page_content="old")])
        before = self.marker.read_bytes()
        with patch.object(cli.os, "replace", side_effect=OSError("publication failure")):
            with self.assertRaisesRegex(OSError, "publication failure"):
                self.build([Document(page_content="new")])
        self.assertEqual(before, self.marker.read_bytes())
        self.assertEqual(self.reopen().get()["documents"], ["old"])
        self.build([Document(page_content="new")])
        self.assertEqual(self.reopen().get()["documents"], ["new"])

    def test_uninitialized_directory_does_not_create_empty_index(self):
        self.db.mkdir()
        with self.assertRaisesRegex(RuntimeError, "No completed snapshot"):
            self.reopen()
        self.assertEqual(list(self.db.iterdir()), [])

    def test_log_cannot_target_index_files(self):
        for path in (self.marker, self.db / "chroma.sqlite3", self.db / "chroma.sqlite3-wal"):
            argv = ["cli", "--db-path", str(self.db), "--log-file", str(path)]
            with (
                self.subTest(path=path),
                patch.object(sys, "argv", argv),
                patch.object(cli, "create_embeddings") as provider,
                self.assertRaisesRegex(ValueError, "log file"),
            ):
                cli.main()
            provider.assert_not_called()
        self.assertFalse(self.db.exists())
