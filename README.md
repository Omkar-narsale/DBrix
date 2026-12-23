<div align="center">

# DBrix — Autonomous Database Intelligence Agent

**A free, self-hosted, security-first AI database agent that turns plain-English questions into verified SQL, fuzzy-corrected entity lookups, and evidence-backed business intelligence.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MySQL](https://img.shields.io/badge/MySQL-8.0-4479A1?logo=mysql&logoColor=white)](https://www.mysql.com/)
[![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.x-D71F00?logo=sqlalchemy&logoColor=white)](https://www.sqlalchemy.org/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20API-F55036)](https://groq.com/)
[![Elasticsearch](https://img.shields.io/badge/Search-Elasticsearch%208%2F9-005571?logo=elasticsearch&logoColor=white)](https://www.elastic.co/)
[![SQLGlot](https://img.shields.io/badge/Validation-SQLGlot%20AST-2E8B57)](https://sqlglot.com/)
[![Tests](https://img.shields.io/badge/pytest-87%20passed%20%7C%201%20skipped-brightgreen?logo=pytest&logoColor=white)](#testing)
[![Mode](https://img.shields.io/badge/Access-Read--Only%20Enforced-critical)](#security-architecture)

[Overview](#overview) • [Architecture](#architecture-diagram) • [Workflow](#investigation-workflow) • [Quick Start](#quick-start-windows-powershell) • [Commands](#interactive-commands) • [Security](#security-architecture) • [Testing](#testing) • [Roadmap](#roadmap)

</div>

---

## Overview

DBrix connects safely to an existing MySQL database and lets users ask questions in natural language from the terminal — without exposing raw credentials, allowing data mutations, or fabricating trends.

| Phase | Capability | Status |
|---|---|---|
| **Phase 1** | MySQL connectivity (`SQLAlchemy` + `PyMySQL`), automatic schema discovery, `output/schema.json` | Completed |
| **Phase 2** | Schema-aware Natural Language → SQL using Groq API (configurable model via `.env`) | Completed |
| **Phase 3** | Prompt-injection guard, SQLGlot AST read-only validator, scope-aware schema checks, hardened executor, result validator, rotating audit log | Completed |
| **Phase 4** | Elasticsearch fuzzy entity matching, confidence thresholds, FK-bridge schema retrieval, safe offline fallback & `--check-search` diagnostics | Completed (live ES test requires running ES server) |
| **Phase 5** | Business question classifier, schema-driven metric engine, bounded root-cause investigation, premise correction, Gross vs Delivered split, concise summary + `details` view | Completed |

---

## Architecture Diagram

```mermaid
flowchart TD
    U["Terminal User Question"] --> PG["Prompt Guardrail (ai/prompt_guard.py)"]
    PG -->|Safe| QC["Question Classifier (intelligence/question_classifier.py)"]
    PG -->|Blocked| LOG["Safe JSON Audit Log (logs/dbrix.log)"]

    QC -->|"Basic Retrieval / Simple Aggregation"| ES["Elasticsearch Fuzzy Search & Schema Retrieval"]
    ES -->|"Available: Matched Entities + FK Subset"| LLM["Groq LLM SQL Generator (ai/sql_generator.py)"]
    ES -->|"Offline: Safe Full-Schema Fallback"| LLM

    LLM --> VAL1["Advanced SQL Validator (SQLGlot AST)"]
    VAL1 --> VAL2["Full Authoritative Schema Validator (schema.json)"]
    VAL2 --> EXEC["Hardened Read-Only Executor (Timeout + Row Cap + Rollback)"]
    EXEC --> RVAL["Independent Result Validator (Empty / NaN / Structure / Truncation)"]
    RVAL --> OUT["Verified Terminal Table"]

    QC -->|"Trend / Business Performance / Root Cause"| PLAN["Bounded Investigation Planner (Query Budget + Cache)"]
    PLAN --> MET["Schema-Driven Metric Analyzer (Zero Hardcoded Columns)"]
    MET --> VAL1
    MET --> VER["Independent Result Verifier (Premise Check + Delta / AOV / Sum Checks)"]
    VER --> SUM["Concise Business Summary + On-Demand details View"]

    OUT --> LOG
    SUM --> LOG
```

---

## Investigation Workflow

```mermaid
sequenceDiagram
    actor User
    participant CLI as DBrix CLI (main.py)
    participant Int as Intelligence Engine
    participant Val as Phase 3 Guardrails
    participant DB as MySQL (dbrix_demo)
    participant Ver as Result Verifier

    User->>CLI: "Why did sales decrease this month?"
    CLI->>Int: Classify intent & discover schema roles
    Int->>Val: Validate every analytical SELECT (SQLGlot + Schema)
    Val->>DB: Execute read-only queries (cached, timeout, rollback)
    DB-->>Int: Raw rows (coverage, KPIs, statuses, products, cities, customers)
    Int->>Ver: Independently verify delta, %, AOV, product & city sums
    Ver-->>CLI: Premise correction ("Sales did not decrease: +70.30%")
    CLI-->>User: Concise Summary + Limitations + Query Count
    User->>CLI: "details"
    CLI-->>User: Paginated SQL queries, verification checks & +/- contributors
```

---

## Project Structure

<details>
<summary><strong>Expand full directory tree</strong></summary>

```text
DBrix/
├── main.py                              # Terminal entry point & command router
├── requirements.txt                     # Python dependencies
├── .env.example                         # Safe placeholder config template
├── .gitignore                           # Excludes .env, venv/, logs/, output/schema.json
├── README.md                            # Project documentation
├── ai/
│   ├── __init__.py
│   ├── prompt_guard.py                  # Early prompt-injection & credential guard
│   └── sql_generator.py                 # Schema-aware Groq Text-to-SQL generator
├── database/
│   ├── __init__.py
│   ├── connection.py                    # Safe URL.create() MySQL engine & health check
│   ├── schema.py                        # Read-only SQLAlchemy Inspector → schema.json
│   ├── sql_validator.py                 # SQLGlot AST read-only, anti-injection & cost guards
│   ├── schema_validator.py              # Table, column, alias, JOIN & DB allowlist validator
│   ├── query_executor.py                # Defense-in-depth executor (timeout, cap, rollback)
│   └── result_validator.py              # Independent empty, NaN/Inf & structure checks
├── search/
│   ├── __init__.py
│   ├── elasticsearch_client.py          # Config, client.info() diagnostics & secret redaction
│   ├── index_manager.py                 # Safe schema + non-PII entity indexer (SHA-256 IDs)
│   ├── fuzzy_search.py                  # Fuzzy entity queries & FK-graph schema retrieval
│   └── entity_normalizer.py             # High/medium/low confidence & ambiguity handling
├── intelligence/
│   ├── __init__.py
│   ├── question_classifier.py           # 5-intent analytical question router
│   ├── metric_analyzer.py               # Dynamic schema-role discovery & cached SQL metrics
│   ├── investigation_planner.py         # Bounded, schema-aware investigation planner
│   ├── root_cause_analyzer.py           # Period comparisons, status splits & +/- movers
│   ├── result_verifier.py               # Premise correction & independent math checks
│   └── insight_generator.py             # Concise default summary + paginated `details` view
├── utils/
│   ├── __init__.py
│   └── logger.py                        # Rotating JSON audit log with secret/email redaction
├── tests/
│   ├── test_sql_validation.py           # 48 unit tests (AST, schema, prompt guard, redaction)
│   ├── test_result_validation.py        # 8 unit tests (result validation & mocked executor)
│   ├── test_integration_dbrix.py        # 6 live read-only MySQL integration tests
│   ├── test_elasticsearch_search.py     # 17 fuzzy, PII, diagnostic & live ES tests
│   └── test_intelligence.py             # 9 BI, premise check & revenue split tests
├── logs/                                # Runtime audit log (gitignored)
└── output/
    └── schema.json                      # Generated schema metadata (gitignored)
```

</details>

---

## Quick Start (Windows PowerShell)

### 1. Clone, create virtual environment & install dependencies

```powershell
git clone https://github.com/Omkar-narsale/DBrix.git
cd DBrix
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials (`.env` is gitignored and never committed):

```powershell
Copy-Item .env.example .env
```

```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=dbrix_readonly
DB_PASSWORD=your_password_here
DB_NAME=dbrix_demo

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_available_model_name

ES_URL=http://localhost:9200
ES_INDEX_NAME=dbrix_metadata
ES_API_KEY=
ES_USERNAME=
ES_PASSWORD=
ES_VERIFY_CERTS=false
ES_HIGH_CONFIDENCE=0.80
ES_MEDIUM_CONFIDENCE=0.60
```

### 3. Discover schema & launch DBrix

```powershell
# Phase 1: Inspect MySQL schema and generate output/schema.json
python main.py --refresh-schema

# Start interactive terminal agent
python main.py
```

<details>
<summary><strong>Optional: Start Local Elasticsearch with Docker (for Phase 4 fuzzy search)</strong></summary>

1. Open **Docker Desktop** on Windows.
2. Start a single-node local Elasticsearch container:

```powershell
docker run -d --name dbrix-es -p 9200:9200 `
  -e "discovery.type=single-node" -e "xpack.security.enabled=false" `
  docker.elastic.co/elasticsearch/elasticsearch:8.17.4
```

3. Diagnose connectivity and build the metadata index:

```powershell
python main.py --check-search
python main.py --sync-search
```

If Elasticsearch is not running, DBrix prints the exact diagnostic reason (e.g., `Connection refused at http://localhost:9200`) and safely falls back to the full `output/schema.json`.

</details>

<details>
<summary><strong>Recommended: Dedicated Read-Only MySQL Account</strong></summary>

Application-level validation is **not** a substitute for database permissions. Do **not** reset your `root` password or modify other databases. In MySQL Workbench, run:

```sql
CREATE USER 'dbrix_readonly'@'localhost' IDENTIFIED BY 'ChooseAStrongPassword!';
GRANT SELECT, SHOW VIEW ON dbrix_demo.* TO 'dbrix_readonly'@'localhost';
FLUSH PRIVILEGES;
```

Then update `DB_USER` and `DB_PASSWORD` in `.env`.

</details>

---

## Interactive Commands

| Command | Where | Description |
|---|---|---|
| `<plain English question>` | Interactive CLI | Runs Text-to-SQL or Phase 5 business investigation |
| `details` | Interactive CLI | Shows paginated SQL queries, query results, verification checks & `+/-` contributors for the last investigation |
| `sync` | Interactive CLI | Creates/refreshes the Elasticsearch index from `schema.json` and approved non-PII entities |
| `check-search` | Interactive CLI | Prints Elasticsearch connection & index diagnostics |
| `schema` | Interactive CLI | Re-runs MySQL schema discovery and refreshes `output/schema.json` (plus ES if connected) |
| `exit` | Interactive CLI | Cleanly closes DB/ES connections and exits |
| `python main.py --refresh-schema` | PowerShell | Refreshes `output/schema.json` and exits |
| `python main.py --sync-search` | PowerShell | Syncs Elasticsearch index and exits |
| `python main.py --check-search` | PowerShell | Runs Elasticsearch diagnostics and exits |

---

## Security Architecture

<details>
<summary><strong>View all 7 defense-in-depth layers</strong></summary>

1. **Prompt Guardrail (`ai/prompt_guard.py`)** — Blocks prompt-injection overrides, system-prompt leaks, API key/password/`.env` requests, and system-DB probing before calling Groq.
2. **Strict LLM Instructions (`ai/sql_generator.py`)** — Requests single read-only MySQL `SELECT` queries grounded only in provided schema metadata.
3. **AST Safety Validation (`database/sql_validator.py`)** — Uses SQLGlot to allow only a single `SELECT` / `WITH ... SELECT` / `UNION` / `INTERSECT` / `EXCEPT`. Rejects DML/DDL/DCL, multi-statements, `/*! ... */` comments, `INTO OUTFILE`/`DUMPFILE`, `@@system_vars`, `SLEEP`/`BENCHMARK`/`LOAD_FILE`/`USER`/`VERSION`, `CROSS JOIN`, excess JOINs, and deep nesting.
4. **Schema Allowlist (`database/schema_validator.py`)** — Enforces the active database allowlist (blocking `mysql`, `information_schema`, `performance_schema`, `sys`, external DBs), validates tables/columns with alias/CTE/subquery scope resolution, and warns on non-FK JOINs.
5. **Hardened Executor (`database/query_executor.py`)** — Re-validates SQL before opening a connection, enforces `max_execution_time` timeout, caps rows (`max_rows=100`), always rolls back, and redacts credentials/hosts from error messages.
6. **PII-Safe Indexing (`search/index_manager.py`)** — Blocks `email`, `customer_name`, `password`, `phone`, `address`, etc., caps cardinality at 200 distinct values, and uses deterministic SHA-256 document IDs.
7. **Sanitized Audit Logging (`utils/logger.py`)** — Logs JSON-line query metadata to `logs/dbrix.log` (gitignored). Redacts `gsk_*` keys, passwords, and emails; **never logs returned customer rows**.

</details>

---

## Testing

```powershell
# Run full pytest suite
pytest -v

# Run unit tests only (no MySQL or Elasticsearch required)
pytest -v tests/test_sql_validation.py tests/test_result_validation.py tests/test_elasticsearch_search.py

# Run Phase 5 intelligence & regression tests
pytest -v tests/test_intelligence.py
```

Latest verified run against `dbrix_demo`:
- **87 passed, 1 skipped, 0 failed** (`pytest -q tests`, `11.01s`).
- The single skipped test (`test_live_elasticsearch_server_sync_and_fuzzy`) requires a running Elasticsearch server on `http://localhost:9200`.

<details>
<summary><strong>Known limitations with the sample <code>dbrix_demo</code> dataset</strong></summary>

- All 6 orders fall within a **15-day window in November 2026** (`2026-11-01` to `2026-11-15`), so month-over-month comparisons are not possible; DBrix transparently falls back to equal 7-day windows (`2026-11-02..2026-11-08` vs `2026-11-09..2026-11-15`) and never labels them as monthly trends.
- No `region` column exists in `customers`; DBrix explicitly discloses using `customers.city` as the geographic proxy.
- Revenue totals are strictly separated into **Gross Order Value** (`195,500.00`), **Delivered Revenue** (`170,000.00`), **Pending Order Value** (`24,000.00`), and **Cancelled Order Value** (`1,500.00`).
- DBrix only matches entities actually present in the database (e.g., `Samsung` is not invented because `dbrix_demo` contains `Laptop`, `Mobile`, `Headphones`, `Keyboard`, and `Monitor`).

</details>

---

## Roadmap

- [x] **Phase 1:** MySQL Integration & Automatic Schema Discovery
- [x] **Phase 2:** Natural Language to SQL (Groq API)
- [x] **Phase 3:** Advanced SQL Validation, Schema Checks, Result Verification & Audit Logging
- [x] **Phase 4:** Elasticsearch Fuzzy Search & Intelligent Schema Retrieval
- [x] **Phase 5:** Business Intelligence, Premise Correction & Root Cause Investigation
- [ ] **Phase 6:** Visualization & Chart Generation *(not started — awaiting approval)*
