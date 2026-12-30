# FinSight — Autonomous Financial Research & Intelligence Agent

Open-source, local-first research over SEC filings. FinSight uses a **LangGraph** supervisor (or dependency-free Python equivalent), optional local LLM planning, hybrid retrieval, a deterministic calculation engine and an independent arithmetic/provenance verifier.

## Results (v0.2)

- **992 dated financial fact records, five real companies**: Alphabet, Amazon, Meta, Tesla, Netflix. 987 normalized Company Facts observations plus five missing observations supplemented from the cited filing snapshot. FY2019–2025 scope. [Source manifest](finsight/data/expanded_manifest.json).
- **39/39 software tests; 28/28 curated regression cases**. [Regression result](evaluation/results.json).
- **Live local Qwen2.5-0.5B-Instruct Q4_0 + LangGraph**: five model planner calls, four executed tools, zero fallbacks, 24 verified numerical claims. [Run record](evaluation/live_agent_smoke.json). Functional smoke test, not a model-accuracy score.
- All five FY2024 linked aggregate three-statement scenarios passed opening/closing balance and cash roll-forward checks. Real Meta FY2024 10-K parsed into 409 local source-linked chunks; retrieval verification passed. [Real data validation](evaluation/real_data_validation.json).
- **FinQA** official public test downloaded (1,147 records). 1,146/1,147 annotated reference programs reproduced expected answers (one exact-rounding difference). [Reference audit](evaluation/finqa_reference_audit.json). This measures execution of supplied programs, not LLM accuracy.
- Actual three-method experiment on one fixed-seed short-context public test example: direct LLM 0/1, RAG 0/1, tool agent 0/1. [Raw smoke result](evaluation/finqa_smoke_results.json). This small CPU smoke is not statistically meaningful. Full 1,147-question model comparison remains unrun; the complete runner can execute it on suitable local hardware.

## Quick start

Python 3.10+; tested Python 3.12. No paid APIs.

~~~bash
python -m pip install -e '.[web,research]'
python -m finsight.cli earnings GOOGL AMZN META --runtime langgraph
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
docker run --rm -p 127.0.0.1:8000:8000 finsight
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

MIT project code. SEC figures and citations, FinQA data and Qwen weights have their own terms. Cite original filings and FinQA Chen et al., EMNLP 2021. Historical research assistance only, no trading or individualized investment recommendation. Verification checks arithmetic and provenance rather than whether an original statement is true. Full LLM benchmarking, 7B Ollama inference, dense-embedding evaluation, broad noncalendar fiscal year normalization, official symbolic program scoring, authentication and production deployment remain separate validation tasks.
