"""LangGraph nodes for the healthcare customer support router."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, cast

from langchain_core.prompts import ChatPromptTemplate

from src.config.constants import (
    CATEGORY_METADATA_MAP,
    DEFAULT_NO_INFO_RESPONSE,
    DEPARTMENT_RESPONSE_PROMPT,
    ESCALATION_FORM_HEADER,
    ESCALATION_RESPONSE_TEMPLATE,
    FORM_SUCCESS_INDICATOR,
    ROUTE_CATEGORY_PROMPT,
    SENTIMENT_CATEGORY_PROMPT,
)
from src.core import get_llm_manager, get_vector_db_manager
from src.models import CustomerSupportAgentState, QueryCategory, QuerySentiment

logger = logging.getLogger(__name__)


def is_streamlit() -> bool:
    """Return True when running inside a Streamlit app."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def is_jupyter() -> bool:
    """Return True when running inside a notebook kernel."""
    if is_streamlit():
        return False

    try:
        from IPython.core.getipython import get_ipython

        shell = get_ipython()

        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


class CategorizeInquiryNode:
    """Classify the customer query into a supported department."""

    def __init__(self) -> None:
        self.llm = get_llm_manager().get_openai_llm()

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        query = support_state["customer_query"]
        prompt = ROUTE_CATEGORY_PROMPT.format(customer_query=query)
        route_category = cast(
            QueryCategory,
            self.llm.with_structured_output(QueryCategory).invoke(prompt),
        )
        logger.info("Query categorized as %s", route_category.categorized_topic)
        return {"query_category": route_category.categorized_topic}


class AnalyzeSentimentNode:
    """Detect customer sentiment for routing decisions."""

    def __init__(self) -> None:
        self.llm = get_llm_manager().get_openai_llm()

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        query = support_state["customer_query"]
        prompt = SENTIMENT_CATEGORY_PROMPT.format(customer_query=query)
        sentiment_category = cast(
            QuerySentiment,
            self.llm.with_structured_output(QuerySentiment).invoke(prompt),
        )
        logger.info("Query sentiment analyzed as %s", sentiment_category.sentiment)
        return {"query_sentiment": sentiment_category.sentiment}


class GenerateDepartmentResponseNode:
    """Run category-filtered retrieval and produce a grounded response."""

    def __init__(self) -> None:
        self.llm = get_llm_manager().get_openai_llm()
        self.vector_db_manager = get_vector_db_manager()

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        categorized_topic = support_state["query_category"]
        query = support_state["customer_query"]
        category_key = categorized_topic.lower()
        metadata_filter = CATEGORY_METADATA_MAP.get(category_key, {})

        retriever = self.vector_db_manager.get_retriever(force_refresh=True)
        if metadata_filter:
            retriever.search_kwargs["filter"] = metadata_filter
        else:
            retriever.search_kwargs.pop("filter", None)

        relevant_docs = retriever.invoke(query)

        if not relevant_docs:
            logger.info(
                "No category-matched docs found for %s; retrying without category filter",
                categorized_topic,
            )
            relaxed_retriever = self.vector_db_manager.get_vector_db().as_retriever(
                search_type="similarity",
                search_kwargs={"k": self.vector_db_manager.settings.RETRIEVER_K},
            )
            relevant_docs = relaxed_retriever.invoke(query)

        retrieved_content = (
            "\n\n".join(doc.page_content for doc in relevant_docs)
            if relevant_docs
            else DEFAULT_NO_INFO_RESPONSE
        )
        prompt = ChatPromptTemplate.from_template(DEPARTMENT_RESPONSE_PROMPT)
        chain = prompt | self.llm
        reply = chain.invoke(
            {
                "customer_query": query,
                "retrieved_content": retrieved_content,
                "department": categorized_topic,
            }
        ).content

        sources = [
            {
                "category": doc.metadata.get("category", "unknown"),
                "source": doc.metadata.get("source", "knowledge_base"),
                "preview": doc.page_content[:160],
            }
            for doc in relevant_docs
        ]

        logger.info(
            "Generated %s response using %s retrieved documents",
            categorized_topic,
            len(relevant_docs),
        )
        return {"final_response": reply, "retrieved_sources": sources}


class EscalationFormNode:
    """Request human-support escalation details."""

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        escalation_info = support_state.get("escalation_cust_info")
        if escalation_info:
            return {"escalation_cust_info": escalation_info}

        if is_jupyter():
            try:
                import ipywidgets as widgets
                from IPython.display import display
                from jupyter_ui_poll import ui_events

                header = widgets.HTML(f"<h3>{ESCALATION_FORM_HEADER}</h3>")
                input_name = widgets.Text(description="Name:")
                input_number = widgets.Text(description="Number:")
                input_email = widgets.Text(description="Email:")
                result: Dict[str, str] = {}
                form_submitted = [False]

                def on_submit(button: widgets.Button) -> None:
                    form_submitted[0] = True
                    result["name"] = input_name.value
                    result["number"] = input_number.value
                    result["email"] = input_email.value
                    button.description = FORM_SUCCESS_INDICATOR

                submit_button = widgets.Button(description="Submit")
                submit_button.on_click(on_submit)
                display(widgets.VBox([header, input_name, input_number, input_email, submit_button]))

                with ui_events() as poll:
                    while not form_submitted[0]:
                        poll(5)
                        time.sleep(0.2)

                return {"escalation_cust_info": result}
            except Exception as exc:
                logger.warning("Notebook escalation form failed: %s", exc)

        logger.info("Human escalation details requested from UI")
        return {
            "escalation_required": True,
            "final_response": (
                "I’m sorry you’re having trouble. Please share your name, email, "
                "and phone number so I can escalate this to a human support agent."
            ),
        }


class OnCallFormNode:
    """Request emergency escalation details for urgent cases."""

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        oncall_info = support_state.get("oncall_cust_info")
        if oncall_info:
            return {"oncall_cust_info": oncall_info}

        if is_jupyter():
            try:
                import ipywidgets as widgets
                from IPython.display import display
                from jupyter_ui_poll import ui_events

                header = widgets.HTML("<h3>Emergency Information Required</h3>")
                input_name = widgets.Text(description="Name:")
                input_number = widgets.Text(description="Number:")
                result: Dict[str, str] = {}
                form_submitted = [False]

                def on_submit(button: widgets.Button) -> None:
                    form_submitted[0] = True
                    result["name"] = input_name.value
                    result["number"] = input_number.value
                    button.description = FORM_SUCCESS_INDICATOR

                submit_button = widgets.Button(description="Submit")
                submit_button.on_click(on_submit)
                display(widgets.VBox([header, input_name, input_number, submit_button]))

                with ui_events() as poll:
                    while not form_submitted[0]:
                        poll(5)
                        time.sleep(0.2)

                return {"oncall_cust_info": result}
            except Exception as exc:
                logger.warning("Notebook on-call form failed: %s", exc)

        logger.info("On-call escalation details requested from UI")
        return {
            "oncall_required": True,
            "final_response": (
                "This sounds urgent. Please share your name and phone number right away "
                "so I can notify the on-call medical team."
            ),
        }


class EscalateToHumanAgentNode:
    """Create the human-support escalation response."""

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        escalation_info = support_state.get("escalation_cust_info", {})
        if not escalation_info:
            return {
                "final_response": (
                    "Your request has been marked for human support. Please provide your "
                    "contact details so we can follow up."
                )
            }

        reference_id = f"REF-{int(time.time())}"
        _ = ESCALATION_RESPONSE_TEMPLATE.format(
            escalation_type="Human Support Agent",
            priority="Medium",
            reference_id=reference_id,
        )
        return {
            "final_response": (
                f"Apologies, {escalation_info.get('name', 'Customer')}. Your request has been "
                f"escalated to a human support agent under reference {reference_id}. We will "
                f"reach out at {escalation_info.get('email', 'your email')} and, if needed, "
                f"call {escalation_info.get('number', 'your phone number')}."
            )
        }


class EscalateToOnCallNode:
    """Create the emergency on-call escalation response."""

    def execute(self, support_state: CustomerSupportAgentState) -> Dict[str, Any]:
        oncall_info = support_state.get("oncall_cust_info", {})
        if not oncall_info:
            return {
                "final_response": (
                    "An urgent medical follow-up is needed. Please provide your name and number "
                    "so the on-call team can contact you immediately."
                )
            }

        reference_id = f"ONCALL-{int(time.time())}"
        return {
            "final_response": (
                f"{oncall_info.get('name', 'Customer')}, your request has been escalated to the "
                f"on-call medical team under reference {reference_id}. They will contact you at "
                f"{oncall_info.get('number', 'your phone number')} as soon as possible. "
                "If this is a life-threatening emergency, call local emergency services now."
            )
        }


def create_categorize_node() -> CategorizeInquiryNode:
    return CategorizeInquiryNode()


def create_sentiment_node() -> AnalyzeSentimentNode:
    return AnalyzeSentimentNode()


def create_response_node() -> GenerateDepartmentResponseNode:
    return GenerateDepartmentResponseNode()


def create_escalation_form_node() -> EscalationFormNode:
    return EscalationFormNode()


def create_oncall_form_node() -> OnCallFormNode:
    return OnCallFormNode()


def create_escalation_node() -> EscalateToHumanAgentNode:
    return EscalateToHumanAgentNode()


def create_oncall_escalation_node() -> EscalateToOnCallNode:
    return EscalateToOnCallNode()
