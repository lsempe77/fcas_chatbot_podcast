---
output:
  pdf_document: default
  html_document: default
---
# FCAS Evidence Synthesis — Architecture Summary

## Short pitch
This app uses retrieval-augmented synthesis: user queries are embedded and matched against a curated FAISS index of research chunks, then only the top, truncated, vetted excerpts are passed to the LLM with explicit instructions to ground claims and cite sources. The combination of domain gating, conservative retrieval thresholds, and strict prompt instructions plus persistent logging makes the system far less prone to hallucination than free-form LLM calls.

---

## Key components
- `app.py` — Gradio UI launcher, logging, ffmpeg PATH handling.
- `data_handler.py` — Loads FAISS index and CSV metadata; initializes `ResearchSynthesizer`.
- `synthesis_qa_backend.py` — Query analyzer, embeddings → FAISS search, study grouping, adaptive filtering/ranking, synthesis prompt assembly and model call.
- `tts_provider.py` + `gradio_callbacks.py` — Typed/dict adapter for multi-speaker Gemini TTS.
- `logs/` — All syntheses, scripts, audio and `app.log` for auditing.

---

## Four short code excerpts (illustrative)

1) Domain gating — reject non-research queries early
```python
# QueryAnalyzer.is_domain_relevant (excerpt)
if any(pattern in query_lower for pattern in non_research_patterns):
    return False, 0.1, f"Query contains non-research pattern: '{pattern}'"
```

2) Retrieval + similarity scoring — embed then FAISS search
```python
embed_result = genai.embed_content(model="models/gemini-embedding-001", content=query)
query_embedding = np.array([embed_result['embedding']], dtype="float32")
distances, indices = self.index.search(query_embedding, self.config.top_k)
# convert distance->similarity, sort and filter by adaptive thresholds
```

3) Synthesis prompt — explicit grounding and citation instruction
```text
SYNTHESIS_INSTRUCTIONS:
1. Direct Answer First: Start with a clear, direct answer to the user's question
2. Evidence-Based: Ground all claims in the provided studies with citations (Author, Year)
FORMAT: Use clear prose. LENGTH: {max_length} maximum.
STUDIES TO SYNTHESIZE:
{studies_context}
```

4) Traceability — logging and persisted artifacts
```python
logging.basicConfig(..., handlers=[FileHandler('logs/app.log'), StreamHandler()])
self.logger.info(f"Similarity range: {worst_score:.4f} to {best_score:.4f}")
# Synthesis and script files are saved to logs/ with timestamps for audit
```

---

## Why this is defensible
- Retrieval-first: model only sees a small set of vetted evidence, not the web or model knowledge alone.
- Domain gating: out-of-scope queries are rejected or redirected to suggestions, preventing unsafe guesses.
- Conservative selection: adaptive thresholds and metadata quality boosts prevent low-evidence syntheses.
- Prompt constraint: the model is explicitly instructed to cite and limit output length.
- Auditability: every synthesis and the retrieval set are logged and saved for review.

---

## Prioritized recommendations (actionable)
1. Enforce per-sentence citations (high impact): require bracketed citations (eg `[1]`) for every factual sentence; flag/regenerate uncited claims.
2. Surface evidence in UI (medium effort): a "Show retrieved evidence" panel listing chunks + similarity scores next to the synthesis.
3. Conservative decoding (easy): set low temperature (0.0–0.3), shorter max tokens, and clear stop sequences on generation calls.

Optional: build automated tests that assert returned claims overlap selected chunks; add a lightweight human-review gate for any output intended for distribution.

---

## Next step (recommended)
I can add this file to the repo (done) and prototype the citation-enforcement post-processor. Tell me which you prefer: (A) prototype citation enforcement, (B) add "Show retrieved evidence" UI panel, (C) implement conservative decoding defaults.

---

## Planned improvements (TODO)
The following items are tracked here so the team remembers to implement them:

- [ ] Prototype citation enforcement in `synthesis_qa_backend.py` to flag uncited claims and optionally force regeneration or mark output as "needs review".
- [ ] Add a "Show retrieved evidence" panel in the Gradio UI to present the selected chunks and similarity scores alongside each synthesis.
- [ ] Set conservative decoding defaults for synthesis (low temperature, reduced max tokens, explicit stop sequences) to reduce creative hallucination.

Feel free to ask me to implement any of these now; I can prototype the citation enforcement first (high impact).

