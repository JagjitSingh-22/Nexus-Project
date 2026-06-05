import streamlit as st
import requests
import fitz  # PyMuPDF
import json

# FastAPI Endpoint URL
API_URL = "http://127.0.0.1:8000/analyze-clause"

# Removed CLAUSE_TYPES since we analyze all types simultaneously

st.set_page_config(
    page_title="Nexus | Agentic Contract Negotiator",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI styling
st.markdown("""
<style>
    .reportview-container {
        background-color: #f0f2f6;
    }
    .main .block-container {
        max-width: 1200px;
        padding-top: 2rem;
    }
    .metric-row {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
    }
    .status-badge {
        padding: 5px 10px;
        border-radius: 5px;
        color: white;
        font-weight: bold;
    }
    .status-approved { background-color: #28a745; }
    .status-redraft { background-color: #dc3545; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/6062/6062638.png", width=100)
    st.title("Nexus AI")
    st.markdown("Agentic RAG using **FastAPI**, **LangGraph**, and **Ollama**.")
    st.divider()
    st.markdown("""
    **How It Works:**
    1. Upload a contract snippet or PDF.
    2. The Auditor, Negotiator, and Judge agents evaluate the contract text against all playbook rules simultaneously in a self-correcting loop.
    """)
    
    st.divider()
    st.subheader("📚 Saved Analyses")
    try:
        saved_response = requests.get(f"http://127.0.0.1:8000/saved-analyses")
        if saved_response.status_code == 200:
            saved_list = saved_response.json().get("saved_analyses", [])
            if saved_list:
                options = {f"{item['filename']} ({item['timestamp'][:16]})": item['report_id'] for item in saved_list}
                selected_label = st.selectbox("Load a previous analysis:", ["-- Select --"] + list(options.keys()))
                
                if selected_label != "-- Select --":
                    report_id = options[selected_label]
                    if st.button("Load Analysis"):
                        st.session_state["loaded_report_id"] = report_id
            else:
                st.info("No saved analyses yet.")
    except Exception:
        st.warning("Could not connect to backend to fetch saved analyses.")

# Main Content
st.title("⚖️ Nexus: Agentic Contract Negotiator")
st.subheader("Automated Legal Review & Playbook Alignment")

# Input Section (Tabs)
tab1, tab2 = st.tabs(["✍️ Manual Text Input", "📄 PDF Upload"])

with tab1:
    manual_text = st.text_area("Paste Contract Text", height=200, placeholder="e.g., Company shall be liable for all direct, indirect, incidental, and consequential damages...")
    submit_manual = st.button("🚀 Analyze Contract", type="primary", key="btn_manual")

with tab2:
    uploaded_file = st.file_uploader("Upload Contract PDF", type=["pdf"])
    pdf_text = ""
    
    if uploaded_file is not None:
        try:
            with st.spinner("Extracting text from PDF..."):
                doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
                for page in doc:
                    pdf_text += page.get_text()
            st.success(f"Extracted {len(pdf_text)} characters from PDF.")
            with st.expander("View Extracted Text"):
                st.text(pdf_text[:1000] + "..." if len(pdf_text) > 1000 else pdf_text)
        except Exception as e:
            st.error(f"Error parsing PDF: {e}")

    if pdf_text:
        pdf_contract_text = st.text_area("Verify / Edit Extracted Contract Text", pdf_text, height=200)
    else:
        pdf_contract_text = st.text_area("Verify / Edit Extracted Contract Text", height=200, disabled=True, placeholder="Upload a PDF first...")
        
    submit_pdf = st.button("🚀 Analyze Contract from PDF", type="primary", disabled=not pdf_text, key="btn_pdf")

def render_report(result):
    # --- Metrics Row ---
    st.markdown('<div class="metric-row">', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    
    status_color = "status-approved" if result.get("status") == "Approved" else "status-redraft"
    status_html = f'<span class="status-badge {status_color}">{result.get("status", "Unknown")}</span>'
    
    m1.metric("Iterations (Loops)", result.get("iterations", 0))
    
    # Format Scores
    initial_score = result.get("initial_evaluation_score", 0.0)
    if initial_score is not None:
        m2.metric("Initial Score", f"{initial_score * 100:.1f}%")
    else:
        m2.metric("Initial Score", "N/A")
        
    score = result.get("evaluation_score", 0.0)
    m3.metric("Final Score", f"{score * 100:.1f}%")
    
    m4.write("**Final Status:**")
    m4.markdown(status_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # --- Content Expanders ---
    with st.expander("🚨 Auditor: Flagged Risks", expanded=True):
        if result.get("flagged_risks") == "No Risks Flagged":
            st.success("The Auditor found NO RISKS! The contract text aligns with the standard playbook.")
        else:
            st.error(result.get("flagged_risks"))
    
    with st.expander("✍️ Negotiator: Draft Proposal", expanded=True):
        st.info(result.get("draft_proposal", "No draft generated."))
        
    with st.expander("⚖️ Evaluator (Judge): Feedback", expanded=False):
        st.write(result.get("evaluation_feedback", "No feedback provided."))
        if score < 0.7:
            st.warning("The score fell below the 0.7 threshold, which triggered the self-correction loop.")
        else:
            st.success("The score passed the acceptable threshold.")
            
    with st.expander("🔍 Original Contract Submitted", expanded=False):
        st.text(result.get("contract_text"))
    
    with st.expander("📚 Playbook Context Applied", expanded=False):
        st.text(result.get("playbook_context", "None"))

# Process Analysis
contract_to_analyze = None
filename = "Manual Entry"

if submit_manual and manual_text:
    contract_to_analyze = manual_text
    st.session_state["loaded_report_id"] = None
elif submit_pdf and pdf_contract_text:
    contract_to_analyze = pdf_contract_text
    filename = uploaded_file.name if uploaded_file else "Uploaded PDF"
    st.session_state["loaded_report_id"] = None
elif submit_manual and not manual_text:
    st.warning("Please enter a contract to analyze.")

# Execution or Loading
if st.session_state.get("loaded_report_id"):
    st.divider()
    st.subheader("🧠 Loaded Analysis Report")
    try:
        report_id = st.session_state["loaded_report_id"]
        res = requests.get(f"http://127.0.0.1:8000/get-audit-report/{report_id}")
        if res.status_code == 200:
            result = res.json()
            render_report(result)
        else:
            st.error("Could not load the report.")
    except Exception as e:
        st.error(f"Error loading report: {e}")

elif contract_to_analyze:
    st.divider()
    st.subheader("🧠 Agentic Analysis Report")
    
    with st.spinner("Agents are analyzing against the playbook... This may take a minute with local Ollama scaling."):
        payload = {
            "contract_text": contract_to_analyze,
            "filename": filename
        }
        
        try:
            # Make request to local FastAPI Agentic Backend
            # Increased timeout to 1800s (30 mins) to support heavy 20B local models
            response = requests.post(API_URL, json=payload, timeout=1800)
            
            if response.status_code == 200:
                result = response.json()
                render_report(result)
            else:
                st.error(f"API Error ({response.status_code}): {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("Failed to connect to the FastAPI backend. Please ensure `fastapi dev main.py` is running on port 8000.")
        except requests.exceptions.Timeout:
            st.error("The agentic loop timed out. Local inference might be struggling or taking longer than 5 minutes.")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
