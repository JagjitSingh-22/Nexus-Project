import json
import re
from typing import TypedDict, Optional, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama
from database import get_rules_by_type, get_all_rules

# Define State
class NegotiationState(TypedDict):
    contract_text: str
    playbook_context: Optional[str]
    flagged_risks: Optional[str]
    draft_proposal: Optional[str]
    evaluation_score: Optional[float]
    initial_evaluation_score: Optional[float]
    evaluation_feedback: Optional[str]
    iterations: int
    final_status: Optional[str]

# Initialize LLMs
# gpt-oss:20b for reasoning
try:
    llm_reasoning = Ollama(model="gpt-oss:20b", temperature=0.1)
    # llama3.2:latest for evaluation
    llm_evaluator = Ollama(model="llama3.2:latest", temperature=0.0)
except Exception as e:
    print(f"Failed to initialize Ollama. Ensure Ollama is running and models are pulled. Error: {e}")
    llm_reasoning = None
    llm_evaluator = None

def auditor_agent(state: NegotiationState) -> Dict[str, Any]:
    """Retrieves rules and flags any risks in the contract text for all clause types."""
    rules = get_all_rules()
    
    # Assemble a comprehensive playbook context
    playbook_context_parts = []
    
    # Group rules by clause_type
    clause_types = set(r["clause_type"] for r in rules)
    for c_type in sorted(clause_types):
        c_rules = [r for r in rules if r["clause_type"] == c_type]
        standard = next((r["text"] for r in c_rules if r["status"] == "Standard"), "None")
        acceptable = next((r["text"] for r in c_rules if r["status"] == "Acceptable"), "None")
        forbidden = next((r["text"] for r in c_rules if r["status"] == "Forbidden"), "None")
        
        playbook_context_parts.append(f"Clause Type: {c_type}\n- Standard Rule: {standard}\n- Acceptable Rule: {acceptable}\n- Forbidden Rule: {forbidden}\n")
        
    playbook_context = "\n".join(playbook_context_parts)
    
    prompt = f"""
    You are an expert legal contract auditor.
    Analyze the following contract text based on the standard, acceptable, and forbidden rules from the playbook for all applicable clause types.
    
    Contract Text: {state['contract_text']}
    
    Playbook Context:
    {playbook_context}
    
    Identify if there are any risks or deviations from the standard and acceptable rules across all 5 clause types.
    If there are risks, briefly specify them for each clause type.
    If the contract text matches or is better than the acceptable or standard rules without any forbidden traits for all types, output exactly "No Risks Flagged".
    """
    
    risks = llm_reasoning.invoke(prompt).strip()
    
    return {
        "playbook_context": playbook_context,
        "flagged_risks": risks,
        "iterations": state.get("iterations", 0)
    }

def initial_evaluator_agent(state: NegotiationState) -> Dict[str, Any]:
    """Judges the original contract text to get a baseline score."""
    if state.get("flagged_risks") == "No Risks Flagged":
        return {"initial_evaluation_score": 1.0}
        
    prompt = f"""
    You are a strict contract judge.
    Evaluate the Original Contract Text against the Playbook Context (which contains Standard, Acceptable, and Forbidden Rules).
    Score its overall faithfulness and risk mitigation on a scale of 0.0 to 1.0. 
    A score of 1.0 means it fully complies with the Standard Rules.
    A score between 0.7 and 0.9 means it aligns well with the Acceptable Rules and avoids the Forbidden Rules.
    A score below 0.7 means it still contains risks or resembles the Forbidden Rules.
    
    Original Contract Text: {state['contract_text']}
    
    Playbook Context:
    {state.get('playbook_context')}
    
    You must return a JSON dictionary with strictly this key:
    "score": a float between 0.0 and 1.0
    
    Output ONLY valid JSON.
    """
    
    response = llm_evaluator.invoke(prompt).strip()
    score = 0.5
    
    try:
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            res_json = json.loads(match.group())
            score = float(res_json.get("score", 0.5))
    except Exception:
        pass
        
    return {"initial_evaluation_score": score}

def negotiator_agent(state: NegotiationState) -> Dict[str, Any]:
    """Drafts a red-line proposal if risks are flagged."""
    if state.get("flagged_risks") == "No Risks Flagged":
        return {"draft_proposal": state['contract_text']}
        
    prompt = f"""
    You are an expert contract negotiator.
    Revise the following Original Contract Text to eliminate the Flagged Risks and align it with the Standard Rule or at least the Acceptable Rule for each clause type.
    If there is Previous Feedback from an evaluator, use it to improve your revision.
    
    Original Contract Text: {state['contract_text']}
    
    Playbook Context:
    {state.get('playbook_context')}
    
    Flagged Risks: {state.get('flagged_risks')}
    Previous Feedback: {state.get('evaluation_feedback', 'None')}
    
    Output ONLY the revised contract text, without any conversational padding or extra formatting.
    """
    
    draft = llm_reasoning.invoke(prompt).strip()
    
    return {
        "draft_proposal": draft,
        "iterations": state.get("iterations", 0) + 1
    }

def evaluator_agent(state: NegotiationState) -> Dict[str, Any]:
    """Judges the faithfulness of the draft proposal to the standard rules."""
    if state.get("flagged_risks") == "No Risks Flagged":
        return {
            "evaluation_score": 1.0, 
            "evaluation_feedback": "Perfect contract, no revision needed.",
            "final_status": "Approved"
        }
        
    prompt = f"""
    You are a strict contract judge.
    Evaluate the Proposed Contract Text against the Playbook Context (which contains Standard, Acceptable, and Forbidden Rules).
    Score its overall faithfulness and risk mitigation on a scale of 0.0 to 1.0. 
    A score of 1.0 means it fully complies with the Standard Rules.
    A score between 0.7 and 0.9 means it aligns well with the Acceptable Rules and avoids the Forbidden Rules.
    A score below 0.7 means it still contains risks or resembles the Forbidden Rules.
    
    Proposed Contract Text: {state.get('draft_proposal')}
    
    Playbook Context:
    {state.get('playbook_context')}
    
    You must return a JSON dictionary with strictly these two keys:
    "score": a float between 0.0 and 1.0
    "feedback": a brief string explaining the reasoning.
    
    Output ONLY valid JSON.
    """
    
    response = llm_evaluator.invoke(prompt).strip()
    
    score = 0.5
    feedback = "Failed to parse JSON evaluation."
    
    try:
        # Find json block in case there's padding
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            res_json = json.loads(match.group())
            score = float(res_json.get("score", 0.5))
            feedback = res_json.get("feedback", "No feedback provided.")
    except Exception as e:
        feedback += f" Error: {e}"
        
    final_status = "Approved" if score >= 0.7 else "Needs Re-drafting"
        
    return {
        "evaluation_score": score,
        "evaluation_feedback": feedback,
        "final_status": final_status
    }

def routing_logic(state: NegotiationState) -> str:
    """Routes back to negotiator if score < 0.7 and iterations < max limits."""
    score = state.get("evaluation_score", 0.0)
    iterations = state.get("iterations", 0)
    
    if score < 0.7 and iterations < 3:
        return "negotiator"
    return END

# Build Graph
graph_builder = StateGraph(NegotiationState)

graph_builder.add_node("auditor", auditor_agent)
graph_builder.add_node("initial_evaluator", initial_evaluator_agent)
graph_builder.add_node("negotiator", negotiator_agent)
graph_builder.add_node("evaluator", evaluator_agent)

graph_builder.set_entry_point("auditor")
graph_builder.add_edge("auditor", "initial_evaluator")
graph_builder.add_edge("initial_evaluator", "negotiator")
graph_builder.add_edge("negotiator", "evaluator")
graph_builder.add_conditional_edges("evaluator", routing_logic)

# Compile LangGraph app
negotiation_loop = graph_builder.compile()
