# FinSight — Autonomous Financial Research & Intelligence Agent

Open-source, local-first research over SEC filings. FinSight uses a **LangGraph** supervisor (or dependency-free Python equivalent), optional local LLM planning, hybrid retrieval, a deterministic calculation engine and an independent arithmetic/provenance verifier.

## Results (v0.3)

- **52 real SEC issuers, 7,450 dated financial observations** in the calendar-year market snapshot (FY2019–2025). [Market data](finsight/data/market_facts.csv) · [Provenance manifest](finsight/data/market_facts.manifest.json). The v0.2 five-company dataset remains unchanged for reproducibility.
- **51 automated tests passed; 28/28 curated SEC regression cases passed.** Tests cover authorization, checkpoint recovery, approval and rejection, optimistic locking, parallel execution, financial identities, evidence tampering and benchmark aggregation.
- **Five-year DCF / linked statements**: an illustrative Meta run yielded 80 verified claims and 11 passing accounting identity checks. A durable parallel Meta/Tesla investigation yielded 160 verified claims, after explicit approval and reopening the checkpoint database.
- **FinQA retrieval, full public split:** 1,147 questions attempted; 1,134 had supporting annotations mapped to our row/passage representation. BM25 recall@8 **82.12%**, lexical hybrid recall@8 **79.36%**. [Full lexical ranking evaluation](evaluation/retrieval_full_lexical.json).
- **Dense retrieval, fixed-seed 60-question pilot:** 58 matched annotations. BM25 recall@8 81.90%, character-vector hybrid 81.90%, MiniLM dense 87.50%, dense/BM25 fusion 84.05%. [Dense ablation](evaluation/retrieval_dense_pilot.json). Encoder is the public all-MiniLM-L6-v2 ONNX checkpoint, not a proprietary embedding API. These are evidence-retrieval scores, not answer accuracy.
- **Answer accuracy:** Qwen2.5-0.5B Q4_0, three uniformly sampled public FinQA questions (seed 42, context cap 2,600 characters): direct 0/3, RAG 0/3, agent 0/3. [Measured raw pilot](evaluation/finqa_v3_pilot.json). This tiny sample is not evidence of comparative quality or a statistically meaningful accuracy estimate. Qwen2.5-7B Q4_0 CPU evaluation was started; [partial checkpoint](evaluation/finqa_qwen7b_progress.json) preserves only completed method observations. Full 1,147-question three-method LLM evaluation remains unrun on suitable acceleration hardware; no full accuracy or agent improvement is claimed.
- Prior live 0.5B model investigation made five planner calls and executed four research tools with zero fallback, producing 24 verified numerical claims. [Trace](evaluation/live_agent_smoke.json). Reference program arithmetic audit: 1,146/1,147 expected answers, not model performance.

The public demo in [docs/](docs/) is a static viewer of actual precomputed LangGraph runs; it is not a hosted LLM service.

## Quick start

Python 3.10+; tested Python 3.12. No paid APIs.

~~~bash
python -m pip install -e '.[web,research]'
python -m finsight.cli earnings GOOGL AMZN META --market --runtime langgraph
python -m finsight.cli dcf META --market --year 2024 --as-of 2025-03-01 --forecast-years 5 --forecast-growth 8 --wacc 10 --terminal-growth 3
python -m finsight.cli audit GOOGL --market --year 2023 --as-of 2026-01-01 --runtime langgraph
python -m finsight.cli compare GOOGL AMZN META TSLA NFLX --expanded --runtime langgraph --year 2024 --as-of 2025-03-01
python -m finsight.cli model TSLA --expanded --runtime langgraph --year 2024 --as-of 2025-03-01 --revenue-change -10 --expense-change 5 --capex-change 10
python -m finsight.cli revisions GOOGL --year 2023 --as-of 2025-02-07
python -m finsight.cli overview GOOGL --year 2023 --as-of 2024-06-30 --json
~~~

### Dashboard

~~~bash
python -m uvicorn finsight.api:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000. Select analysis, companies, fiscal year, filing cutoff, Python/LangGraph runtime, and local Ollama/deterministic mode. Inspect metrics, citations, trace and export JSON. To use five-company data, set environment variable FINSIGHT_FACTS to finsight/data/expanded_facts.csv before starting. Set FINSIGHT_CORPUS to a local filing JSONL corpus to enable document retrieval.

~~~bash
docker build -t finsight .
docker run --rm -p 127.0.0.1:8000:8000 -e FINSIGHT_API_KEY -v finsight-runs:/data finsight
~~~

### Local LLM planning (Ollama or GGUF)

Recommended bigger model: Qwen2.5-7B-Instruct (Apache-2.0 weights). Install [Ollama](https://ollama.com/), start the server, and pull the model:

~~~bash
ollama pull qwen2.5:7b
python -m finsight.cli earnings GOOGL AMZN --ollama --runtime langgraph --question "Investigate earnings growth versus cash generation."
~~~

Or use a local GGUF model without Ollama:

~~~bash
pip install llama-cpp-python
python -m finsight.cli earnings META --gguf /path/to/model.gguf --runtime langgraph
~~~

The CPU test used [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) Q4_0 from the official Qwen repository. Model weights are not included (~429 MB). The bigger 7B Ollama model and optional semantic embedding endpoint were not measured here. For full evaluation use hardware with enough RAM/VRAM; CPU can be very slow.

## Durable sessions and authenticated local deployment

Set a strong secret key in your shell (do not commit it), then start:

~~~bash
export FINSIGHT_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export FINSIGHT_FACTS=finsight/data/market_facts.csv
export FINSIGHT_RUN_DB=reports/runs.db
uvicorn finsight.api:app --host 127.0.0.1 --port 8000
~~~

The dashboard accepts the key in memory. Enable **Durable session & approval gates** for named-session history, persisted research, approval before scenarios and resumable checkpoints. API endpoints:

- `POST /api/runs`: create a durable run; for model/scenario/DCF/forecast, return an approval gate before any tools when approval is enabled.
- `POST /api/runs/{id}/resume`: approve, reject or resume with bounded `max_steps`.
- `GET /api/runs/{id}`, `GET /api/sessions/{session}/runs`: inspect private durable history.
- `GET /health`: public readiness endpoint.

Pass `X-API-Key` for authenticated operations. The deployment forces a secret of at least 24 characters. This is a single-owner API-key mode, not enterprise multi-tenant IAM. The Docker Compose stack binds to loopback, persists SQLite and model weights, and requires no paid services:

~~~bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:7b
~~~

For Internet hosting, use TLS and reverse-proxy rate limits, per-user authentication, protected storage, resource limits, and an appropriately sized inference host. A persistent public backend has not been provisioned. For a no-cost static demo, enable GitHub Pages on the main branch's /docs directory. Build sample data with `python -m evaluation.demo`.

## Architecture

~~~mermaid
flowchart TD
  A[Research objective, company, year, as-of] --> B[Initialize bounded state]
  B --> P[LangGraph plan node]
  P --> D{Validated pending action?}
  D -->|Tool| T[Execute financial or retrieval tool]
  T --> E[Point-in-time facts and dated chunks]
  E --> M[Decimal expressions and provenance]
  M --> O[Observe output, select follow-up]
  O --> P
  D -->|Finish or budget| V[Re-evaluate claims and validate evidence]
  V -->|Pass| R[Research report + trace + evidence ledger]
  V -->|Fail| X[Withhold results]
~~~

LLM selects only an action from a bounded allowlist. Required tasks cannot be skipped; optional actions respond to prior observations. Invalid responses are explicitly labeled fallbacks. No model-generated shell commands, raw SQL or arbitrary URLs. Both runtimes share planning and execution functions. LangGraph uses plan and execute nodes, conditional edges, and recursion/step budgets.

| Task | Capabilities |
| --- | --- |
| Earnings quality | Cash conversion, growth divergence, accrual gap, capex/receivables flags and disclosure follow-up |
| Point-in-time analysis | Latest eligible fact as of filing date; revisions by accession, missing-data abstention |
| Peer intelligence | Calendar-year USD normalization, comparable profiles, dashboard comparison |
| Reconciliation | Reported revenue/cost/profit and balance identities including temporary equity when reported |
| Scenario | Hypothetical operating shocks with explicit tax assumptions |
| Linked three-statement model | Aggregate projected income, balance sheet and cash flows, opening/closing balance checks, capex, D&A, working capital and financing assumptions |
| Filing research | BM25 + character-vector hybrid ranking, optional dense Ollama embeddings; cutoff-filtered text/table passages |

The linked model is an **aggregate one-period scenario**, not a granular analyst forecast. No dividends or debt issuance; fixed opening liabilities, assumptions for depreciation and incremental working capital. Flags indicate investigation questions, not allegations or established causes.

## SEC dataset and research retrieval

[SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), [Financial Statement Data Sets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets).

The original 114-fact regression snapshot is sourced from [Alphabet FY2024](https://www.sec.gov/Archives/edgar/data/1652044/000165204425000014/goog-20241231.htm), [Amazon FY2024](https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm), [Meta FY2024](https://www.sec.gov/Archives/edgar/data/1326801/000132680125000017/meta-20241231.htm), and [Alphabet FY2023](https://www.sec.gov/Archives/edgar/data/1652044/000165204424000022/goog-20231231.htm). The expanded dataset was built from actual downloaded SEC Company Facts JSON responses and supplements; the manifest records endpoints, original SHA-256 hashes and record counts. Raw documents are not redistributed.

Annual December-year-end US GAAP USD facts only; preserves accession/year/filed date. Unsupported and ambiguous tags are not guessed. Missing operating expenses may be derived from revenue less operating income in the projection and explicitly labeled. Gross capex means gross cash PP&E purchases; issuer FCF definitions can differ. Amazon liabilities in the base snapshot are summed from listed components. Temporary equity is preserved when separately reported.

~~~bash
# Supply an accurate descriptive SEC User-Agent including your contact email.
python -m finsight.sec --cik 1652044 --ticker GOOGL --user-agent "FinSight Research your-email@example.com" --output googl.csv
python -m finsight.sec --json companyfacts.json --ticker GOOGL --output googl.csv
python -m finsight.cli overview GOOGL --facts googl.csv --year 2024 --as-of 2025-02-07
~~~

Retrieve annual filing text using SEC submissions, preserve block and table-row boundaries, index by section, fiscal year and filing date. Run:

~~~bash
python -m finsight.corpus --cik 1326801 --ticker META --year 2024 --as-of 2025-02-07 --user-agent "FinSight Research your-email@example.com" --output meta.jsonl
python -m finsight.cli research META --corpus meta.jsonl --runtime langgraph --question "What drove infrastructure capital spending?"
# Optional semantic retrieval: ollama pull nomic-embed-text; add --semantic.
~~~

The parser was tested on real Meta filing HTML downloaded from SEC. It also supports cached HTML with explicit --html, --accession, --filed and --source fields. Provide accurate SEC User-Agent contact information, cache responses, and follow fair-access guidance.

## Benchmark reproducibility

Full FinQA inference is compute-intensive. Run it locally with an accelerated open-weight model:

~~~bash
python -m evaluation.finqa --download --audit-gold --output reports/finqa_reference.json
python -m evaluation.retrieval --data datasets/finqa_test.json --output reports/retrieval.json
python -m evaluation.finqa --data datasets/finqa_test.json --model qwen2.5:7b --output reports/full_finqa.json --resume
~~~

For distributed evaluation, use the same model, dataset, seed, context limit and shard count for each disjoint shard; the index ranges from 0 to count-1:

~~~bash
python -m evaluation.finqa --data datasets/finqa_test.json --model qwen2.5:7b --shard-count 20 --shard-index 0 --output reports/shard-0.json --resume
python -m evaluation.aggregate reports/shard-*.json --output reports/combined.json
~~~

The manual GitHub Actions workflow can run a shard on an owner-configured self-hosted runner with Ollama; it does not auto-create resources or run a costly full evaluation. The aggregation script refuses incomplete/mixed shards. MiniLM retrieval: obtain `tokenizer.json` and `onnx/model.onnx` (locally named `model.onnx`) from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), install `.[embeddings]`, and pass `--minilm /local/model-dir` to CLI or retrieval evaluation.

## Evaluation

~~~bash
python -m unittest discover -s tests -v
python -m evaluation.benchmark --output evaluation/results.json
python -m evaluation.finqa --download --audit-gold --output evaluation/finqa_reference_audit.json

# Full public test, all methods. Takes substantial time on CPU:
python -m evaluation.finqa --data datasets/finqa_test.json --model qwen2.5:7b --output evaluation/full_results.json
# Fixed-seed pilot:
python -m evaluation.finqa --data datasets/finqa_test.json --gguf /path/to/model.gguf --limit 20 --seed 42 --output evaluation/pilot.json
~~~

[FinQA](https://github.com/czyssrs/FinQA) supplies report text, tables, questions, reference programs and answers. Direct LLM gets bounded report context, RAG gets top-ranked chunks, and tool agent gets retrieved evidence, generates a bounded DSL formula, validates operands and retrieved table rows, executes deterministic arithmetic and retries once with expanded retrieval if invalid. Gold labels never enter prompts, retrieval, or inference. Local evaluation uses five-decimal half-up numerical match or yes/no equality; official symbolic program accuracy is not claimed. Official-format prediction files are exported for the original evaluator. Partial runs are checkpointed; errors/abstentions count as incorrect. The small model smoke is retained including errors; don't use it as a resume accuracy claim. [Evaluation protocol](evaluation/README.md).

## Repository structure

~~~
finsight/
  agent.py       shared planning, tool dispatch, observations and verification
  graph.py       LangGraph conditional tool loop
  llm.py         Ollama + local llama.cpp adapters
  engine.py      Decimal expression engine, scenario and linked statements
  store.py       dated point-in-time evidence
  sec.py         Company Facts normalization and download
  corpus.py      SEC filing HTML ingestion and retrieval
  retrieval.py   BM25, character vectors and optional dense embeddings
  cli.py/api.py  CLI and FastAPI research dashboard
  data/          curated regression and expanded factual datasets
evaluation/      regression, FinQA runner, measured validation records
tests/           automated tests
.github/workflows/ CI
~~~

## License and limitations

MIT project code. SEC figures and citations, FinQA data and Qwen weights have their own terms. Cite original filings and FinQA Chen et al., EMNLP 2021. Historical research assistance only, no trading or individualized investment recommendation. Verification checks arithmetic and provenance rather than whether an original statement is true. Full LLM benchmarking, 7B GPU performance, noncalendar fiscal-year normalization, official symbolic program scoring and a persistent multi-tenant public deployment remain separate validation tasks. No market price or investment guidance is provided.
