import sys
from pathlib import Path

import streamlit as st

# Ensure src package is importable from root
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

from src.core import get_vector_db_manager
from src.main import AICustomerRouter
from src.utils import load_custom_knowledge_base, process_documents


def initialize_router() -> AICustomerRouter:
    return AICustomerRouter(init_vector_db=False)


def initialize_custom_db(uploaded_file) -> str:
    if uploaded_file is None:
        return "No file uploaded. Please upload a .json, .txt, .pdf, or .docx file."

    try:
        raw_bytes = uploaded_file.read()
        documents = load_custom_knowledge_base(raw_bytes, uploaded_file.name)
        processed_docs = process_documents(documents)
        vector_db_manager = get_vector_db_manager()
        vector_db_manager.initialize_vector_db(processed_docs)
        vector_db_manager.get_retriever(force_refresh=True)
        return f"Custom knowledge base initialized from '{uploaded_file.name}' with {len(processed_docs)} documents."
    except Exception as exc:
        return f"Failed to initialize custom DB: {exc}"


def render_result(result: dict) -> None:
    st.markdown("### Routing Result")
    st.write(f"Category: {result.get('query_category', 'Unknown')}")
    st.write(f"Sentiment: {result.get('query_sentiment', 'Unknown')}")
    st.markdown("### Response")
    st.write(result.get("final_response", "No response generated."))

    if result.get("retrieved_sources"):
        with st.expander("Retrieved Context"):
            for index, source in enumerate(result["retrieved_sources"], start=1):
                st.write(
                    f"{index}. [{source.get('category', 'unknown')}] "
                    f"{source.get('source', 'knowledge_base')}"
                )
                st.caption(source.get("preview", ""))

    if result.get("escalation_required"):
        st.markdown("### Human Support Escalation")
        with st.form("human_escalation_form"):
            name = st.text_input("Name")
            email = st.text_input("Email")
            number = st.text_input("Phone number")
            submit_human = st.form_submit_button("Escalate to Human Support")

        if submit_human:
            follow_up = st.session_state.router.run_support_query(
                st.session_state.pending_query,
                escalation_cust_info={
                    "name": name,
                    "email": email,
                    "number": number,
                },
                thread_id="streamlit-session",
            )
            st.session_state.last_result = follow_up
            st.rerun()

    if result.get("oncall_required"):
        st.markdown("### Emergency Escalation")
        st.error(
            "This looks medically urgent. If this is a life-threatening emergency, "
            "contact local emergency services immediately."
        )
        with st.form("oncall_escalation_form"):
            name = st.text_input("Name", key="oncall_name")
            number = st.text_input("Phone number", key="oncall_number")
            submit_oncall = st.form_submit_button("Notify On-Call Team")

        if submit_oncall:
            follow_up = st.session_state.router.run_support_query(
                st.session_state.pending_query,
                oncall_cust_info={
                    "name": name,
                    "number": number,
                },
                thread_id="streamlit-session",
            )
            st.session_state.last_result = follow_up
            st.rerun()


def main():
    st.set_page_config(
        page_title="Healthcare Support Router",
        page_icon="🤖",
        layout="wide"
    )

    st.title("Healthcare Support Router")
    st.markdown(
        "Ask healthcare support questions, route them by department, and escalate negative or urgent cases with the built-in support workflow."
    )

    if "router" not in st.session_state:
        st.session_state.router = initialize_router()
        st.session_state.status = "Default healthcare vector database is ready."
        st.session_state.last_result = None
        st.session_state.pending_query = ""

    sidebar = st.sidebar
    sidebar.header("Router Status")
    sidebar.write("### Database Status")
    sidebar.write(st.session_state.status)
    sidebar.write("### Supported Departments")
    sidebar.write("Billing")
    sidebar.write("Appointments")
    sidebar.write("Records")
    sidebar.write("Insurance")

    uploaded_file = st.file_uploader(
        "Upload your own knowledge base",
        type=["json", "txt", "pdf", "docx"],
        help="Uploading a file replaces the current vector database with your documents."
    )

    if uploaded_file is not None and st.button("Upload and Initialize Custom DB"):
        status_message = initialize_custom_db(uploaded_file)
        st.session_state.status = status_message
        st.success(status_message)

    st.markdown("---")
    user_query = st.text_area("Ask the support router", height=150)

    if st.button("Submit Query"):
        if not user_query.strip():
            st.warning("Please enter a question before submitting.")
        else:
            try:
                result = st.session_state.router.run_support_query(
                    user_query,
                    thread_id="streamlit-session",
                )
                st.session_state.pending_query = user_query
                st.session_state.last_result = result
            except Exception as exc:
                st.error(f"Error while processing query: {exc}")

    result = st.session_state.get("last_result")
    if result:
        render_result(result)

    st.markdown("---")
    st.markdown(
        "###### Notes: The default healthcare knowledge base loads automatically. "
        "Upload `.json`, `.txt`, `.pdf`, or `.docx` documents to replace the active vector database."
    )


if __name__ == "__main__":
    main()
