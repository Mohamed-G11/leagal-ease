# Sprint 4 progress

Branch `feat/legal-pdf-ingestion`. Local deadline December 1, 2026.

## Corpus and evaluation data

- Raw release contains 60 distinct legal texts represented by 62 primary-source PDFs. The two editions of the Labour Code count as one act, as do the French gazette and Arabic copies of Law 2025-9. The raw legacy target preserves 10 older files with pending provenance, including guides and commentary.
- The default native-text export produced 2,736 chunks from 51 of the 62 primary PDFs. The other 11, all marked Arabic in the inventory, remain in raw storage. The processed DVC target includes per-document extraction counts.
- The original Arabic Labour Code and health-insurance PDF each yielded zero chunks in baseline extraction. Tesseract produced Arabic on sampled pages but showed reading-order and recognition errors. The Ministry of Social Affairs edition of the Labour Code yielded 696 chunks and 422 distinct section labels without OCR.
- NFKC normalization and wrapped-heading handling improved the Arabic 2025 reform from 17 chunks and two section labels to 29 chunks and 24 labels. French baseline counts were 924 chunks and 493 distinct labels for the company code and 26 chunks and 22 labels for JORT 61. Chunking now preserves UTF-8 characters across token boundaries.
- Release validation passed with 100 unique questions, 80 source-cited answers and 20 unanswerable cases. The language mix is 81 French, 15 Tunisian Darija and four Arabic. All citation URLs match the corpus inventory. Legal source versions are scoped by the cited provisions and texts.

## Local storage and repository

- The live GitHub remote exposes only `main` at `ccbab8f`. The project contains a dense retriever and Groq generation. Team E0/E1/E2 experiment refs remained unavailable. The local evaluator uses the historical dense Chroma collection and a separate, local answer generator.
- DVC snapshots cover both raw PDF directories, the evaluation directory and the derived Sprint 4 export. The two small raw CSV manifests remain Git-tracked.
- A new local clone with an empty cache restored all four targets through `dvc pull` from a filesystem mirror, and release validation passed.
- DagsHub credentials, team branch integration and external publishing are deferred. [Handoff commands](SPRINT4.md).

## Testing and evaluation

- Targeted Sprint 4 validation passed. Broader API and real-model evaluation results are tracked below as they complete.
- The dense baseline successfully retrieved eight documents for seed case `tn-001`. Ollama failed to allocate the cached Llama model on both GPU and CPU. A smaller-model retry is in progress.

