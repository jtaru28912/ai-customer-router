# Customer Support Router Agentic RAG System

This project builds an intelligent healthcare customer support router using LangGraph, OpenAI models, and Retrieval-Augmented Generation (RAG). The system analyzes a support query, classifies it into the right department, detects sentiment, and either answers with department-specific retrieved context or escalates the case to human support or an on-call medical team.

![Intelligent Router Agentic RAG System Workflow](https://i.imgur.com/NMz7KjG.png)

## Overview

The application is focused on one healthcare support workflow:

- Query categorization into billing, appointments, records, or insurance
- Sentiment analysis into positive, neutral, negative, or distress
- Category-aware RAG retrieval from a Chroma vector database
- Human escalation for negative cases
- On-call escalation for distress or urgent medical cases
- Streamlit-based UI for asking queries and collecting escalation details

## Intelligent Router Agentic RAG System Workflow

### 1. Query Categorization and Sentiment Analysis

The system uses an OpenAI chat model to analyze each incoming support query and determine:

- **Query Category**
  - Billing
  - Appointments
  - Records
  - Insurance
- **User Sentiment**
  - Positive
  - Neutral
  - Negative
  - Distress


### 2. Intelligent Routing

Routing is based on the `query_category` and `query_sentiment` values:

- **Positive / Neutral**
  - Route to the department-specific RAG node
- **Negative**
  - Ask the user for contact details in the Streamlit form
  - Escalate to a human support agent
- **Distress**
  - Ask the user for urgent contact details in the Streamlit form
  - Escalate to the on-call medical team

### 3. Knowledge Base Integration (RAG)

The router uses a Chroma vector database to ground responses in uploaded or default healthcare documents.

- Category filters are applied for billing, appointments, records, and insurance
- If category-filtered retrieval returns no matches, the system retries with a broader search
- Retrieved context is passed into the response prompt so the answer stays grounded in the knowledge base


### 4. Escalation Mechanism

Escalation is handled in two steps:

- The workflow first identifies that escalation is required
- The Streamlit UI then collects the required user details and resubmits them into the graph

This avoids notebook-only widget behavior inside Streamlit and prevents the event-loop issue that occurs when `ipywidgets` logic is executed in a Streamlit thread.

## Routing Summary

| Sentiment | Category | Route |
| --- | --- | --- |
| Positive / Neutral | Billing | Billing RAG workflow |
| Positive / Neutral | Appointments | Appointments RAG workflow |
| Positive / Neutral | Records | Records RAG workflow |
| Positive / Neutral | Insurance | Insurance RAG workflow |
| Negative | Any category | Human support escalation |
| Distress | Any category | On-call doctor escalation |

## Key Benefits

- Fast handling of routine healthcare support queries
- Department-specific answers grounded in a custom knowledge base
- Reduced support load through intelligent automation
- Safer triage through sentiment-based escalation
- Better customer experience with personalized routing

## Current App Behavior

This repository now ships one primary user flow only:

- **Healthcare Support Router**

The earlier ReAct and conversational demo flows are not part of the notebook-based healthcare router and have been removed from the active Streamlit experience and main runtime path.

## Supported Knowledge Base Formats

The app supports loading these document types into the vector database:

- `.json`
- `.txt`
- `.pdf`
- `.docx`

The default knowledge base is loaded from `healthcare_db.json`. Uploading a new file in the Streamlit UI replaces the active vector database with the uploaded content.

## Architecture

The application is organized around the healthcare router workflow:

- **Config**: Centralized settings and prompt constants
- **Core**: OpenAI model setup and Chroma vector database management
- **Agents**: LangGraph-based healthcare support router
- **Models**: State and validation schemas for the workflow
- **Nodes**: Categorization, sentiment, RAG response, and escalation nodes
- **Utils**: Logging, knowledge-base loading, and document processing helpers

### Modular Architecture Diagram

```mermaid
graph TD
    START([START]) --> A[categorize_inquiry]
    A --> B[analyze_inquiry_sentiment]
    B --> C{sentiment}
    C -->|Positive / Neutral| D[generate_department_response]
    C -->|Negative without details| E[accept_user_input_escalation]
    C -->|Negative with details| F[escalate_to_human_agent]
    C -->|Distress without details| G[accept_user_input_oncall]
    C -->|Distress with details| H[escalate_to_oncall_team]
    D --> END([END])
    E --> END
    F --> END
    G --> END
    H --> END
```

## Installation

1. Create a virtual environment
   ```bash
   python -m venv venv
   ```

2. Activate it
   ```bash
   venv\Scripts\activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Running the App

### Streamlit UI

```bash
streamlit run streamlit_app.py
```

### CLI Support Chat

```bash
python -m src.main
```

### Refresh the Default Vector Database

```bash
python -m src.main --refresh-db
```

## Programmatic Usage
```python
from src.main import AICustomerRouter

router = AICustomerRouter()

result = router.run_support_query("How do I book an appointment?")
print(result["query_category"])
print(result["query_sentiment"])
print(result["final_response"])
```

For escalation flows:

```python
result = router.run_support_query("I am very unhappy with the billing issue")

if result.get("escalation_required"):
    follow_up = router.run_support_query(
        "I am very unhappy with the billing issue",
        escalation_cust_info={
            "name": "Alex",
            "email": "alex@example.com",
            "number": "9999999999",
        },
    )
    print(follow_up["final_response"])
```

## Project Structure

```text
ai-customer-router/
├── streamlit_app.py
├── main.py
├── healthcare_db.json
├── README.md
├── requirements.txt
├── pyproject.toml
└── src/
    ├── agents/
    ├── config/
    ├── core/
    ├── models/
    ├── nodes/
    └── utils/
```

## Code Organization and Key Components

### State Management
- **File**: `src/models/states.py`
- **Purpose**: Defines the `CustomerSupportAgentState`, `QueryCategory`, and `QuerySentiment` models used by the healthcare router.

### Node Definitions
- **File**: `src/nodes/__init__.py`
- **Purpose**: Contains categorization, sentiment, RAG response, escalation form, and escalation response nodes.

### Graph Construction
- **File**: `src/agents/__init__.py`
- **Purpose**: Builds the LangGraph healthcare support router and handles conditional routing for response or escalation.

### Vector Database and RAG
- **File**: `src/core/__init__.py`
- **Purpose**: Manages embeddings, vector store initialization, and retriever creation for the current session.

### Knowledge Base Loading
- **File**: `src/utils/__init__.py`
- **Purpose**: Loads `.json`, `.txt`, `.pdf`, and `.docx` files and converts them into LangChain documents.

## Notes

- The default healthcare database is initialized automatically for the current session.
- Streamlit uses native forms for escalation to avoid notebook event-loop errors.
- Notebook-style `ipywidgets` forms are only used in Jupyter environments.
- PDF support requires the `pypdf` package in the environment.
