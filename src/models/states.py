"""State and validation models for the healthcare support router."""

from typing import Optional, TypedDict, Literal

from pydantic import BaseModel, Field


class CustomerSupportAgentState(TypedDict, total=False):
    """LangGraph state for the healthcare support workflow."""

    customer_query: str
    query_category: str
    query_sentiment: str
    escalation_cust_info: dict
    oncall_cust_info: dict
    final_response: str
    escalation_required: bool
    oncall_required: bool
    retrieved_sources: list[dict]


class QueryCategory(BaseModel):
    """Validated routing category returned by the LLM."""

    categorized_topic: Literal["Billing", "Appointments", "Records", "Insurance"] = Field(
        description="Best department to handle the customer's question."
    )


class QuerySentiment(BaseModel):
    """Validated sentiment returned by the LLM."""

    sentiment: Literal["Positive", "Neutral", "Negative", "Distress"] = Field(
        description="Detected user sentiment for routing and escalation."
    )


class EscalationInfo(BaseModel):
    """Human-support escalation contact details."""

    name: str
    email: str
    number: str
    reason: Optional[str] = None


class OnCallInfo(BaseModel):
    """Emergency escalation contact details."""

    name: str
    number: str
    symptoms: Optional[str] = None
