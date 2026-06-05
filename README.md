# Nexus - Agentic Contract Negotiator

Nexus is a production-grade Agentic RAG system built to audit, negotiate, and evaluate legal contract clauses. 

## The Agentic Loop

The core engine of Nexus is a self-correcting cyclic workflow (built with LangGraph) that orchestrates local AI models and a vector database precisely mimicking human legal review.

1. **The Auditor Agent**:
   - Analyzes incoming contract clauses against a vector database (`Qdrant`) of a proprietary "Legal Playbook".
   - Retrieves the optimal "Standard Rule" and dangerous "Forbidden Rule" using semantic search (`all-MiniLM-L6-v2`).
   - Uses `gpt-oss:20b` via Ollama to determine if the submitted clause poses any business risk.

2. **The Negotiator Agent**:
   - Triggered only if risks are flagged.
   - Takes the identified risks, the original clause, and the standard rule to draft an optimized red-line proposal. It attempts to rewrite the clause effectively aligning it with corporate standards.

3. **The Evaluator Agent (The Judge)**:
   - Uses `llama3.2:latest` locally to grade the Negotiator's draft.
   - Calculates a numerical score (0.0 to 1.0) on how faithfully the red-line mitigates the risk and removes forbidden traits.

4. **Self-Correction (LangGraph Routing)**:
   - If the Judge scores the draft **below 0.7**, the workflow routes the feedback *back* to the Negotiator Agent.
   - The Negotiator incorporates the judge's feedback and re-drafts the clause.
   - This iterative loop guarantees high-quality outputs even on edge cases, capping out at a maximum iteration limit to govern cost and duration.

## Architecture & Tech Stack

- **Backend**: FastAPI
- **Orchestration**: LangGraph
- **Vector DB**: Qdrant (Local via `qdrant_db`)
- **Embeddings**: `all-MiniLM-L6-v2` (HuggingFace/SentenceTransformers)
- **Local LLMs**: Ollama (Reasoning: `gpt-oss:20b`, Evaluation: `llama3.2:latest`)

## Getting Started

1. Create a Python Virtual Environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Or .\venv\Scripts\activate on Windows
   ```

2. Install Dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Initialize the Vector DB:
   ```bash
   python database.py
   ```

4. Ensure Ollama is running locally with the requisite models pulled:
   ```bash
   ollama run gpt-oss:20b
   ollama run llama3.2:latest
   ```

5. Run the API Server:
   ```bash
   fastapi dev main.py
   # OR
   python main.py
   ```

## Endpoints

- `POST /analyze-clause`: Invokes the entire LangGraph loop for a provided clause and clause_type (e.g., "Limitation of Liability").
- `POST /upload-contract`: Registers a full contract into the workspace.
- `GET /get-audit-report/{report_id}`: Retrieves the score, feedback, and draft proposal of a previously analyzed clause.
