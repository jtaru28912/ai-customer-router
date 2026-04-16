"""Main entry point and facade for the healthcare support router."""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional, cast

from src.agents import AgentFactory, CustomerSupportAgent
from src.core import get_vector_db_manager
from src.utils import (
    LoggerSetup,
    load_knowledge_base,
    print_config_summary,
    process_documents,
    validate_api_keys,
)

logger = LoggerSetup.get_logger()


class AICustomerRouter:
    """Facade over the healthcare customer support workflow."""

    def __init__(self, init_vector_db: bool = False):
        logger.info("Initializing AI Customer Router")
        validate_api_keys()
        print_config_summary()

        vector_db_manager = get_vector_db_manager()
        if init_vector_db:
            self._setup_vector_db()
        else:
            vector_db_manager.ensure_vector_db_initialized()

        self.support_agent = cast(CustomerSupportAgent, AgentFactory.create_agent("support"))
        if self.support_agent is None:
            raise RuntimeError("Failed to create support agent")

        logger.info("Healthcare support router initialized successfully")

    def _setup_vector_db(self) -> None:
        logger.info("Setting up vector database")
        knowledge_base = load_knowledge_base()
        processed_docs = process_documents(knowledge_base)
        get_vector_db_manager().initialize_vector_db(processed_docs)
        logger.info("Vector database setup completed")

    def run_support_query(
        self,
        query: str,
        escalation_cust_info: Optional[dict] = None,
        oncall_cust_info: Optional[dict] = None,
        thread_id: str = "default",
    ) -> Dict[str, Any]:
        logger.info("Processing support query: %s...", query[:80])
        return self.support_agent.run(
            customer_query=query,
            escalation_cust_info=escalation_cust_info,
            oncall_cust_info=oncall_cust_info,
            thread_id=thread_id,
        )

    def interactive_support_chat(self) -> None:
        logger.info("Starting interactive support chat")
        print("=" * 60)
        print("AI Healthcare Customer Support Chat")
        print("Type 'quit', 'exit', or 'bye' to end the conversation")
        print("=" * 60)

        while True:
            try:
                user_input = input("\nYour question: ").strip()
                if user_input.lower() in ["bye", "close", "quit", "terminate", "exit", "see you"]:
                    print("\nThank you for using our support. Have a great day.")
                    break
                if not user_input:
                    continue

                result = self.run_support_query(user_input)
                print(f"\nCategory: {result.get('query_category', 'Unknown')}")
                print(f"Sentiment: {result.get('query_sentiment', 'Unknown')}")
                print(f"\nSupport Agent: {result.get('final_response', 'No response generated.')}")

                if result.get("escalation_required"):
                    escalation_info = {
                        "name": input("Name: ").strip(),
                        "email": input("Email: ").strip(),
                        "number": input("Phone number: ").strip(),
                    }
                    follow_up = self.run_support_query(
                        user_input,
                        escalation_cust_info=escalation_info,
                    )
                    print(f"\nSupport Agent: {follow_up.get('final_response', 'No response generated.')}")

                if result.get("oncall_required"):
                    oncall_info = {
                        "name": input("Name: ").strip(),
                        "number": input("Phone number: ").strip(),
                    }
                    follow_up = self.run_support_query(
                        user_input,
                        oncall_cust_info=oncall_info,
                    )
                    print(f"\nSupport Agent: {follow_up.get('final_response', 'No response generated.')}")
            except KeyboardInterrupt:
                print("\n\nChat interrupted. Goodbye.")
                break
            except Exception as exc:
                logger.error("Error in support chat: %s", exc)
                print(f"An error occurred: {exc}")


def main() -> None:
    try:
        router = AICustomerRouter(init_vector_db=False)
        if len(sys.argv) > 1 and sys.argv[1] == "--refresh-db":
            router._setup_vector_db()
            print("Vector database refreshed successfully.")
            return
        router.interactive_support_chat()
    except Exception as exc:
        logger.error("Fatal error: %s", exc)
        print(f"Fatal error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
