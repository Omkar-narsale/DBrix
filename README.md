# DBrix — Autonomous Database Intelligence Agent

## Completed Phases
- **Phase 1:** MySQL connection (SQLAlchemy + PyMySQL), automatic read-only schema discovery, and `output/schema.json` generation.
- **Phase 2:** Schema-aware Natural Language to SQL (Text-to-SQL) powered by the Groq API.
- **Phase 3:** Advanced SQL validation, schema-aware table/column/JOIN validation, prompt-injection guardrails, hardened query execution, independent result validation, safe audit logging, and a `pytest` test suite.

## Project Structure

```text
DBrix/
├── main.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── ai/
│   ├── __init__.py
│   ├── prompt_guard.py
│   └── sql_generator.py
├── database/
│   ├── __init__.py
│   ├── connection.py
│   ├── schema.py
│   ├── sql_validator.py
│   ├── schema_validator.py
│   ├── query_executor.py
│   └── result_validator.py
├── utils/
│   ├── __init__.py
│   └── logger.py
├── tests/
│   ├── test_sql_validation.py
│   ├── test_result_validation.py
│   └── test_integration_dbrix.py
├── logs/                    (gitignored, created at runtime)
│   └── dbrix.log
└── output/
    └── schema.json          (gitignored)
```

## Phase 3 Security & Reliability Pipeline

```text
User Question
      ↓
Prompt Guardrail (prompt injection, credential/system-DB probing)
      ↓
Groq LLM (SQL Generation)
      ↓
SQL Parsing & Advanced Validation (SQLGlot AST, single SELECT/CTE,
  no DML/DDL/INTO OUTFILE/@@vars/dangerous functions/CROSS JOIN)
      ↓
Schema Validation (dbrix_demo allowlist, tables, columns, aliases, JOIN FKs)
      ↓
Hardened Query Execution (defense-in-depth guard, timeout, row cap, rollback)
      ↓
Independent Result Validation (empty, NaN/Inf, structure, truncation warnings)
      ↓
Verified Results + Safe JSON Audit Log (secrets & customer rows never logged)
```

## Setup & Commands (Windows PowerShell)

```powershell
cd C:\Users\Omkar\Desktop\DBrix
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run Phase 1 schema refresh:

```powershell
python main.py --refresh-schema
```

Run the interactive DBrix agent:

```powershell
python main.py
```

Run the Phase 3 `pytest` suite:

```powershell
pytest -v
```

Run unit tests only (no MySQL required):

```powershell
pytest -v tests/test_sql_validation.py tests/test_result_validation.py
```

## Recommended: Dedicated Read-Only MySQL Account

Application-level validation is **not** a substitute for database-level permissions. Do **not** reset your `root` password or modify other databases. In MySQL Workbench, run:

```sql
CREATE USER 'dbrix_readonly'@'localhost' IDENTIFIED BY 'ChooseAStrongPassword!';
GRANT SELECT, SHOW VIEW ON dbrix_demo.* TO 'dbrix_readonly'@'localhost';
FLUSH PRIVILEGES;
```

Then update only `DB_USER` and `DB_PASSWORD` in `.env`:

```env
DB_USER=dbrix_readonly
DB_PASSWORD=ChooseAStrongPassword!
```

This guarantees MySQL itself blocks any `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, or access to other databases even if application code were ever bypassed.

## Safe Audit Logging

Runtime query events are written to `logs/dbrix.log` (gitignored, rotating at 1 MB × 3 backups) as JSON lines containing:
- Timestamp, user question, generated SQL, validation status/reason, execution status, duration (ms), row count, and warnings.
- **Never logged:** API keys, DB passwords, connection URLs, returned customer rows, or email addresses.
