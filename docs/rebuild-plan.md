# Askit rebuild and learning plan

**Goal** — A user can upload a document, ask a follow-up, inspect the supporting page, and tell when the system lacks evidence. A developer can explain a wrong answer from its trace, reproduce it, and show whether a fix helped.

**Proposed scope** — Keep biomedical document Q&A as the first use case. Start with one API, one ingestion worker, Qdrant and the existing Next.js UI. Use LangSmith for traces and experiments. Keep model selection configurable across Fireworks, Nebius and other providers. Start with a single host and test its limits before deciding whether to move SQLite or split services.

## How we will learn

Each milestone is a small change we can run and review independently. Before coding, draw the data flow, explain the concept and predict a failure. Reproduce it on a tiny fixture, inspect the trace or local record, make one change, then compare the same cases. Close with a regression test, a short debugging note and a question you can answer from the evidence.

For each experiment record the hypothesis, exact command, code revision and local diff fingerprint, corpus and dataset versions, provider and model IDs, prompt and configuration hashes, before/after metrics, failed examples, cost, decision and rollback. Keep secrets and private text out of these records.

## Starting evidence

- Prior review of this working tree found 88 passing tests and 3 expected PDF failures. Ruff and TypeScript passed. The frontend production build failed to load SWC. A local edit makes a macOS binary mandatory for Linux builds. Record a fresh baseline after preserving the changes.
- Local COVID-QA files contain 1,252 train, 267 validation and 246 test rows. On the first 50 test rows, 17 had all labeled relevant passages in train, 11 had some and 22 had none by exact text match. This checks source availability, not semantic equivalence or live Qdrant contents.
- To reproduce, map each key in `all_relevant_sentence_keys` through `documents_sentences` to its parent in `documents`. Compare each row's unique relevant passages with the set of training passages. Report unmapped and unlabeled rows separately. The full test file has one row with unresolved keys and four with empty relevance labels. 39 test responses have `adherence_score=false`. Review generated references against evidence before treating them as correct.

## Milestones

| Step | What we build and why | Debugging exercise and completion check |
| --- | --- | --- |
| 0. Preserve and reproduce | Save the current work, branch from the reviewed base, inventory entry points and turn off automatic paid evals. Fix portable dependency installation, use lockfiles, and add offline CI. Remove unused paths in small reviewed diffs. | Recreate the SWC failure, explain optional platform packages, then verify a clean Linux build and local build. Run backend tests, lint and type checks with no cloud credentials. Startup must leave eval datasets untouched. |
| 1. Build one complete path | Trace one synthetic document through upload, extraction, chunk ID, scoped search, answer and citation in the UI. Preserve source name, page and offsets through ranking. Start with BM25 and a stub generator. Keep the existing hybrid path available for comparison. | Put different values in two users' documents. Verify both users receive only their own evidence. Verify a question without evidence gets an explicit abstention. Show exactly which page justified an answer. |
| 2. Make failures observable | Replace Opik across ask, streaming, worker, OCR, prompt registry, configuration, tests and eval UI. Introduce LangSmith with a local logging fallback. Give generation, embeddings, reranking, OCR and judging independent provider configuration. | Force an expansion timeout and a tracing outage. Follow a request through fallback and completion. Inspect a captured outbound trace for a synthetic sensitive marker, including nested runs and errors. No raw private content may escape. |
| 3. Establish trustworthy evals | Create isolated, versioned benchmark indexes and cache keys. Add an explicit CLI for corpus preparation, offline scoring, LangSmith experiments and comparison. Display run ID, date, sample size, versions and failures in the UI. | Remove a known passage from a test fixture. Distinguish missing evidence from retrieval failure. Rebuild twice without new duplicates. Change one prompt and verify a distinct run. User uploads cannot affect benchmark candidates. |
| 4. Improve retrieval | Compare BM25, dense, hybrid, rank fusion, reranking and query expansion one change at a time. Then test chunk boundaries, candidate count, final context size and history-aware rewriting. | Find evidence retrieved at rank 15 and lost before generation. Compare ranks before and after reranking. Simulate a cold cache, stale index, timeout and zero lexical matches. Keep a change only when the comparison supports it. |
| 5. Improve answer quality and guardrails | Treat document text as untrusted data. Enforce scope in code, bound input and context, require valid source IDs and check claim support. Distinguish partial answers, conflicting evidence, abstention and service failure. Decide what must be validated before streaming. | Test an irrelevant document, contradictory tables, an instruction embedded in a PDF, an invalid citation and an unavailable retriever. Check both streaming and regular responses. An outage must not appear as a successful answer with no evidence. |
| 6. Harden ingestion and state | Handle scans, tables, columns and figures. Bound file reads, page count and retries. Track partial writes, deduplicate uploads, persist S3 hashes and make deletion recoverable. Restore bounded chat history and remove deleted checkpoints. | Interrupt a batch, replay a job, restart mid-chat, delete a document and repeat a query. Verify terminal job states, no duplicate or stale evidence, correct session ownership and no resurrected history. Retire the three PDF expected failures as they pass. |
| 7. Rehearse production | Exercise registration through deletion in a clean deployment. Test streaming errors, cancellation, provider limits, concurrent uploads, readiness, backups and restore. Add alerts, a rollback procedure and sampled online quality checks. | Replay a provider outage under load. Measure first token time, completion time, error rate and cost. Restore a backup and roll back an index or model version. Document observed limits and the release decision. |

## How we will score improvements

Keep three tests separate so we know where to intervene.

1. **Retrieval** — Build a fixed pool of deduplicated source documents with distractors. Search the whole pool for each question. Keep labels and answers outside the index. Track corpus coverage, labeled evidence recall at 5 and 20, first relevant rank, and precision at 5. Compare candidate and final ranks using stable source IDs. Review unlabeled hits because pooled relevance labels may be incomplete.
2. **Generation** — Supply verified evidence directly to the generator. Score correctness, supported claims, citation validity and completeness. Compare the judge with human ratings on a small, diverse sample and inspect disagreements before using it to choose models.
3. **End to end** — Run the real upload and ask flows on small, human-checked fixtures covering PDFs, tables, follow-ups, ambiguous questions, missing evidence, conflicting sources and outages. Measure correct supported answers, false refusals and correct abstentions separately. Count errors and timeouts in the denominator.

Use train for development, validation for tuning and a frozen holdout for release. Group duplicate questions across splits before comparison. Keep the historic 50-question results labeled as legacy. Reserve fresh examples for the final comparison since the historic set has already informed development.

Begin with 10 deterministic smoke cases, then a fixed 50-case validation subset, then the full validation split. Compare the same questions in pairs, inspect gains and losses by category and estimate uncertainty with paired bootstrap intervals. Repeat close model comparisons. Never select a configuration by repeatedly inspecting the holdout.

**Release rule** — Require zero observed cross-user evidence, private trace leaks and invalid citation IDs in the regression suite. Compare supported correctness against the baseline alongside abstention, latency and cost. Set numerical quality and performance budgets after the baseline, before tuning. If the improvement is uncertain, retain the simpler configuration and collect more evidence.

## LangSmith and provider credits

- Use separate development, evaluation and production projects. Group turns by opaque thread ID. Link ingestion and queries with document version IDs. Record routing, retrieval ranks, reranker changes, model calls, retries, token usage, latency, guardrail decisions and final status. Allow readable text for synthetic fixtures. For private traffic, use an allowlist of metadata and verify every nested run before enabling export.
- Track LangSmith credits separately from provider inference charges. Verify coverage, expiry and pricing in the account before the first paid run. Start offline, estimate a small pilot, reconcile actual usage, then set per-run example, token, concurrency and spend limits. Treat unknown costs as unknown. Disable paid evaluation on startup and in default CI.
- Compare Fireworks and Nebius with the same inputs and rubric. First change only the generator while holding retrieval and judge fixed. Test embeddings with separately versioned indexes. Record any fallback model as a separate condition. Track cost per supported correct answer, including retries and judging as separate line items.

See the LangSmith guides on [trace structure](https://docs.langchain.com/langsmith/observability-concepts), [masking](https://docs.langchain.com/langsmith/mask-inputs-outputs), [RAG evaluation](https://docs.langchain.com/langsmith/evaluate-rag-tutorial) and [cost tracking](https://docs.langchain.com/langsmith/cost-tracking).

## First lesson

Create a synthetic two-page document with a known value on page two. Predict what the user sees when the page is absent, when it ranks sixth with five context slots, and when the generator misreads a retrieved value. Record the page text, chunk ID, candidate rank, final context, answer and citation for each case. The lesson is complete when we can identify the first failing stage and choose a test that would catch it next time.
