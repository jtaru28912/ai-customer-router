"""Agent implementation for the healthcare customer support router."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Minimal base agent used by the healthcare router."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        logger.info("Agent initialized: %s", name)

    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """Execute the agent."""


class CustomerSupportAgent(BaseAgent):
    """Healthcare customer support agent using LangGraph routing."""

    def __init__(self):
        super().__init__(
            name="CustomerSupportAgent",
            description="Healthcare customer support router with Agentic RAG",
        )
        self.graph = None
        self.memory = MemorySaver()

    def _setup_graph(self) -> None:
        from src.models import CustomerSupportAgentState
        from src.nodes import (
            create_categorize_node,
            create_escalation_form_node,
            create_escalation_node,
            create_oncall_escalation_node,
            create_oncall_form_node,
            create_response_node,
            create_sentiment_node,
        )

        categorize_node = create_categorize_node()
        sentiment_node = create_sentiment_node()
        response_node = create_response_node()
        escalation_form_node = create_escalation_form_node()
        escalation_node = create_escalation_node()
        oncall_form_node = create_oncall_form_node()
        oncall_node = create_oncall_escalation_node()

        workflow = StateGraph(CustomerSupportAgentState)
        workflow.add_node("categorize_inquiry", categorize_node.execute)
        workflow.add_node("analyze_inquiry_sentiment", sentiment_node.execute)
        workflow.add_node("generate_department_response", response_node.execute)
        workflow.add_node("accept_user_input_escalation", escalation_form_node.execute)
        workflow.add_node("escalate_to_human_agent", escalation_node.execute)
        workflow.add_node("accept_user_input_oncall", oncall_form_node.execute)
        workflow.add_node("escalate_to_oncall_team", oncall_node.execute)

        def determine_route(state: dict) -> str:
            sentiment = state.get("query_sentiment")
            if sentiment == "Negative":
                return "escalate_to_human_agent" if state.get("escalation_cust_info") else "accept_user_input_escalation"
            if sentiment == "Distress":
                return "escalate_to_oncall_team" if state.get("oncall_cust_info") else "accept_user_input_oncall"
            return "generate_department_response"

        workflow.add_edge(START, "categorize_inquiry")
        workflow.add_edge("categorize_inquiry", "analyze_inquiry_sentiment")
        workflow.add_conditional_edges(
            "analyze_inquiry_sentiment",
            determine_route,
            [
                "accept_user_input_escalation",
                "escalate_to_human_agent",
                "accept_user_input_oncall",
                "escalate_to_oncall_team",
                "generate_department_response",
            ],
        )
        workflow.add_edge("accept_user_input_escalation", END)
        workflow.add_edge("escalate_to_human_agent", END)
        workflow.add_edge("accept_user_input_oncall", END)
        workflow.add_edge("escalate_to_oncall_team", END)
        workflow.add_edge("generate_department_response", END)

        self.graph = workflow.compile(checkpointer=self.memory)
        logger.info("Customer support graph compiled")

    def run(
        self,
        customer_query: str,
        escalation_cust_info: Optional[dict] = None,
        oncall_cust_info: Optional[dict] = None,
        thread_id: str = "default",
    ) -> Dict[str, Any]:
        if self.graph is None:
            self._setup_graph()

        assert self.graph is not None, "Graph failed to initialize"

        config = {"configurable": {"thread_id": thread_id}}
        initial_state: Dict[str, Any] = {"customer_query": customer_query}
        if escalation_cust_info:
            initial_state["escalation_cust_info"] = escalation_cust_info
        if oncall_cust_info:
            initial_state["oncall_cust_info"] = oncall_cust_info

        final_state: Dict[str, Any] = {}
        for event in self.graph.stream(initial_state, config=config, stream_mode="values"):
            final_state = event
        return final_state


class AgentFactory:
    """Factory for creating supported agents."""

    _agents_registry = {"support": CustomerSupportAgent}

    @classmethod
    def create_agent(cls, agent_type: str) -> Optional[BaseAgent]:
        agent_class = cls._agents_registry.get(agent_type)
        if agent_class is None:
            logger.warning("Agent type not found: %s", agent_type)
            return None
        agent = agent_class()
        logger.info("Agent created: %s", agent_type)
        return agent
