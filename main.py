from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import uuid
import os
import json
from datetime import datetime

# Import our agentic workflow
from agents import negotiation_loop

app = FastAPI(
    title="Nexus - Agentic Contract Negotiator",
    description="API for evaluating and negotiating contract clauses via an Agentic RAG workflow.",
    version="1.0.0"
)

class ClauseRequest(BaseModel):
    clause: str
    clause_type: str

class ContractRequest(BaseModel):
    contract_text: str
    filename: Optional[str] = "Manual Entry"

class AuditReport(BaseModel):
    report_id: Optional[str] = None
    filename: Optional[str] = None
    timestamp: Optional[str] = None
    contract_text: str
    flagged_risks: str
    playbook_context: Optional[str]
    initial_evaluation_score: Optional[float]
    draft_proposal: Optional[str]
    evaluation_score: Optional[float]
    evaluation_feedback: Optional[str]
    status: str
    iterations: int

# Directory to store saved reports
SAVED_ANALYSES_DIR = "saved_analyses"
os.makedirs(SAVED_ANALYSES_DIR, exist_ok=True)

@app.get("/")
async def root():
    return {
        "message": "Welcome to the Nexus Agentic Contract Negotiator API",
        "endpoints": {
            "POST /analyze-clause": "Analyze a single contract text",
            "POST /upload-contract": "Upload a full contract text",
            "GET /get-audit-report/{report_id}": "Retrieve a past analysis report",
            "GET /saved-analyses": "Get a list of all saved analyses"
        }
    }

@app.post("/upload-contract")
async def upload_contract(request: ContractRequest):
    """
    Endpoint to upload a full contract.
    For this agentic MVP, we acknowledge the contract but focus the pipeline on individual clause analysis. 
    """
    return {
        "message": "Contract received.",
        "status": "success",
        "instruction": "Please use /analyze-clause to process individual clauses through the Agentic Loop."
    }

@app.post("/analyze-clause", response_model=AuditReport)
async def analyze_clause(request: ContractRequest):
    """
    Trigger the Agentic Loop for a given contract text containing multiple clauses.
    """
    try:
        initial_state = {
            "contract_text": request.contract_text,
            "iterations": 0
        }
        
        # Invoke LangGraph Workflow
        final_state = negotiation_loop.invoke(initial_state)
        
        report_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        report = AuditReport(
            report_id=report_id,
            filename=request.filename,
            timestamp=timestamp,
            contract_text=final_state.get("contract_text", ""),
            flagged_risks=final_state.get("flagged_risks", ""),
            playbook_context=final_state.get("playbook_context"),
            initial_evaluation_score=final_state.get("initial_evaluation_score"),
            draft_proposal=final_state.get("draft_proposal"),
            evaluation_score=final_state.get("evaluation_score"),
            evaluation_feedback=final_state.get("evaluation_feedback"),
            status=final_state.get("final_status", "Reviewed"),
            iterations=final_state.get("iterations", 0)
        )
        
        file_path = os.path.join(SAVED_ANALYSES_DIR, f"{report_id}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(report.json())
        
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Workflow failed: {str(e)}")

@app.get("/get-audit-report/{report_id}", response_model=AuditReport)
async def get_audit_report(report_id: str):
    """
    Fetch the findings for a previously analyzed clause from disk.
    """
    file_path = os.path.join(SAVED_ANALYSES_DIR, f"{report_id}.json")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audit report not found.")
        
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        return AuditReport(**data)

@app.get("/saved-analyses")
async def get_saved_analyses():
    """
    Returns a list of all saved analyses for the UI dropdown.
    """
    saved_list = []
    for file_name in os.listdir(SAVED_ANALYSES_DIR):
        if file_name.endswith(".json"):
            file_path = os.path.join(SAVED_ANALYSES_DIR, file_name)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    saved_list.append({
                        "report_id": data.get("report_id"),
                        "filename": data.get("filename", "Unknown"),
                        "timestamp": data.get("timestamp", "")
                    })
            except Exception:
                continue
                
    # Sort by timestamp descending
    saved_list.sort(key=lambda x: x["timestamp"], reverse=True)
    return {"saved_analyses": saved_list}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
