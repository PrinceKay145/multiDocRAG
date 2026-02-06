# TODO - Future Enhancements

## Completed Features ✅

- [x] Basic multi-document RAG system
- [x] Source attribution (show PDF filename and page number)
- [x] Query history logging (JSONL format)
- [x] CLI configuration with argparse

## High Priority 🔥

### 4. Multi-Format Document Support
**Complexity**: Medium
**Impact**: High - Makes system more versatile

- [ ] Add support for .txt files
- [ ] Add support for .md (Markdown) files
- [ ] Add support for .docx (Word documents)
- [ ] Add support for .html files
- [ ] Implement automatic format detection based on file extension
- [ ] Update `load_documents()` function to handle multiple loaders

**Implementation Notes**:
- Use `TextLoader` for .txt files
- Use `UnstructuredMarkdownLoader` for .md files
- Use `Docx2txtLoader` for .docx files
- Create a factory pattern for loader selection

---

### 5. Document Management Commands
**Complexity**: Medium
**Impact**: High - Better control over knowledge base

- [ ] List all indexed documents with metadata
  - Show document count, total chunks, creation date
- [ ] Add new documents without rebuilding entire database
  - Incremental addition to existing vector store
- [ ] Remove specific documents from index
  - Delete chunks belonging to specific file
- [ ] Update/re-index specific documents
- [ ] Show document statistics (chunks per doc, size, etc.)

**Potential CLI commands**:
```bash
python multiDocRAG.py --list-docs
python multiDocRAG.py --add-doc ./new_file.pdf
python multiDocRAG.py --remove-doc "thesis.pdf"
python multiDocRAG.py --stats
```

---

### 6. Improved Retrieval Strategies
**Complexity**: Medium
**Impact**: High - Better answer quality

- [ ] Implement MMR (Maximal Marginal Relevance)
  - Retrieve diverse results, not just similar ones
  - Reduces redundancy in retrieved chunks
- [ ] Add similarity score thresholds
  - Filter out low-relevance chunks
  - Show confidence scores with answers
- [ ] Display relevance scores in output
  - Help users understand answer quality
- [ ] Add option to choose retrieval strategy
  - Similarity search (default)
  - MMR
  - Similarity score threshold

**CLI additions**:
```bash
python multiDocRAG.py --retrieval-strategy mmr
python multiDocRAG.py --min-similarity 0.7
python multiDocRAG.py --show-scores
```

---

## Medium Priority 📋

### 7. Conversational Memory
**Complexity**: High
**Impact**: High - Enable multi-turn conversations

- [ ] Implement conversation history tracking
- [ ] Add context window management
- [ ] Support follow-up questions that reference previous context
- [ ] Add `--reset` command to clear conversation
- [ ] Store conversation chains in memory or database

**Example**:
```
User: "What is RAG?"
Assistant: "RAG stands for..."
User: "How does it work?" <- Should understand "it" refers to RAG
```

---

### 8. Answer Re-ranking with Cross-Encoders
**Complexity**: High
**Impact**: Medium - Improved answer precision

- [ ] Add cross-encoder model for re-ranking retrieved chunks
- [ ] Implement two-stage retrieval:
  1. Fast bi-encoder retrieval (current)
  2. Precise cross-encoder re-ranking
- [ ] Make re-ranking optional (adds latency)
- [ ] Add benchmarking to measure improvement

---

### 9. Hybrid Search (Keyword + Semantic)
**Complexity**: High
**Impact**: Medium - Better for specific queries

- [ ] Implement BM25 keyword search
- [ ] Combine with existing semantic search
- [ ] Add weighting parameter (keyword vs semantic ratio)
- [ ] Useful for exact matches (names, dates, technical terms)

**CLI addition**:
```bash
python multiDocRAG.py --search-mode hybrid --keyword-weight 0.3
```

---

## Lower Priority / Nice to Have 💡

### 10. Web UI
**Complexity**: Medium
**Impact**: Medium - Better UX for non-technical users

- [ ] Build Gradio interface
  - Alternative: Streamlit
- [ ] File upload functionality
- [ ] Chat-style interface
- [ ] Display sources as collapsible sections
- [ ] Download query history

---

### 11. Answer Evaluation & Feedback
**Complexity**: Low
**Impact**: Low - Quality tracking

- [ ] Add thumbs up/down for answers
- [ ] Log feedback with queries
- [ ] Generate quality reports
- [ ] Use feedback for fine-tuning (future)

---

### 12. Advanced Features (Research)
**Complexity**: Very High
**Impact**: Variable

- [ ] Multi-modal support (images, tables in PDFs)
- [ ] Query expansion and rewriting
- [ ] Automatic summarization of long documents
- [ ] Citation generation (proper academic citations)
- [ ] Export answers as formatted reports
- [ ] Integration with external APIs (Wikipedia, arXiv)
- [ ] Parallel query processing
- [ ] Distributed vector store for massive document sets

---

## Code Quality & DevOps

- [ ] Add unit tests for core functions
- [ ] Add integration tests for end-to-end flow
- [ ] Set up GitHub Actions for CI/CD
- [ ] Add type hints throughout codebase
- [ ] Improve error handling and logging
- [ ] Add performance benchmarking suite
- [ ] Create Docker container for easy deployment
- [ ] Add configuration file support (YAML/JSON)

---

## Documentation

- [ ] Add API documentation
- [ ] Create tutorial videos or GIFs
- [ ] Add more usage examples
- [ ] Document architecture decisions
- [ ] Add troubleshooting guide
- [ ] Create contribution guidelines

---

## Notes

- Features are roughly ordered by implementation priority within each section
- Complexity estimates are approximate
- Impact is based on user value and usability improvements
- Some features may be split into smaller incremental updates
