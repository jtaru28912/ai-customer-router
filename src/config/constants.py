"""
Constants module for AI Customer Router.

Defines all prompt templates, metadata mappings, and constants used throughout
the application. Centralizing constants makes maintenance and updates easier.
"""

# Prompt Templates for LLM

ROUTE_CATEGORY_PROMPT = """
Analyze the customer's query and determine which department should handle it.

The available departments are:
- billing: Questions about payments, invoices, insurance coverage
- appointments: Questions about scheduling, doctor appointments, availability
- records: Questions about medical records, test results, health history
- insurance: Questions about insurance coverage, claims, benefits

Customer Query: {customer_query}

Respond with ONLY the department name (one word: billing, appointments, records, or insurance).
"""

SENTIMENT_CATEGORY_PROMPT = """
Analyze the customer's emotional tone and sentiment in their query.

The sentiment categories are:
- positive: Customer is satisfied, happy, or grateful
- neutral: Customer is asking a factual question without emotional language
- negative: Customer is frustrated, annoyed, or dissatisfied
- distress: Customer is in crisis, emergency, severe distress, or needs urgent help

Customer Query: {customer_query}

Respond with ONLY the sentiment category (one word: positive, neutral, negative, or distress).
"""

DEPARTMENT_RESPONSE_PROMPT = """
You are a helpful healthcare support assistant. Answer the customer's question using ONLY the information provided below.
If the information is not sufficient to answer their question, politely explain that and offer to escalate to a human agent.

Customer Query: {customer_query}

Retrieved Department Information:
{retrieved_content}

Department: {department}

Please provide a clear, professional, and empathetic response based on the information above. If someone asks to give summary of your capabilities give them in few pointesr the category what all you can do based on the information retrieved by the retrieved content. If the information is not sufficient to answer their question, politely explain that and offer to escalate to a human agent.
"""

ESCALATION_RESPONSE_TEMPLATE = """
Thank you for contacting our healthcare support team. 

Your request has been escalated to our {escalation_type}.

Escalation Details:
- Type: {escalation_type}
- Priority: {priority}
- Reference ID: {reference_id}

We will get back to you shortly. Your patience is greatly appreciated.
"""

ESCALATION_FORM_HEADER = "Information Required for Escalation"

WAITING_INDICATOR = "Processing your request..."

FORM_SUCCESS_INDICATOR = "Information received. Thank you for your patience."

DEFAULT_NO_INFO_RESPONSE = """
I apologize, but I don't have specific information in our knowledge base to answer your question at this moment.

Please provide me with more details so I can better assist you, or I can escalate your request to our support team.
"""

# Category to Vector DB Metadata Mapping
# Maps query categories to metadata filters for document retrieval

CATEGORY_METADATA_MAP = {
    "billing": {"category": "billing"},
    "appointments": {"category": "appointments"},
    "records": {"category": "records"},
    "insurance": {"category": "insurance"}
}

# Escalation Configuration

ESCALATION_RULES = {
    "negative": {
        "type": "human_support",
        "priority": "medium",
        "description": "Customer escalated due to negative sentiment"
    },
    "distress": {
        "type": "on_call_team",
        "priority": "high",
        "description": "Customer escalated due to distress"
    }
}

# Department Information

DEPARTMENTS = {
    "billing": {
        "name": "Billing Department",
        "description": "Handles payment, invoicing, and financial queries"
    },
    "appointments": {
        "name": "Appointments Department",
        "description": "Handles scheduling and appointment-related queries"
    },
    "records": {
        "name": "Medical Records Department",
        "description": "Handles medical records and health information queries"
    },
    "insurance": {
        "name": "Insurance Department",
        "description": "Handles insurance coverage and claims queries"
    }
}

# Sentiment Labels

SENTIMENTS = {
    "positive": "Customer is satisfied",
    "neutral": "Customer is asking a neutral question",
    "negative": "Customer is frustrated or dissatisfied",
    "distress": "Customer is in distress or emergency"
}

# Application-wide Constants

MAX_RETRIES = 3
TIMEOUT_SECONDS = 30
MAX_DOCUMENT_LENGTH = 4000

# Logging Configuration

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
