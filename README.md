# 📈 Financial RAG AI Agent & Real-time Stock Analyzer

An intelligent, multi-tool AI Agent designed for the financial sector. This application leverages the power of Large Language Model (LLMs) to dynamically decide whether to retriever real-time stock market data from the internet or perform Retrieval-Augmented Generation (RAG) to extract insights from internal financial reports.

## ✨ Key Features

*   **Multi-Tool Agentic Workflow:** Uses LangChain's Tool Calling architecture. The agent autonomously routes user queries to the appropriate tool (Web API or Local Database).
* **Real-time Market Data:** Integrates `yfinance` to fetch live stock prices and currency information.

*   **Advanced RAG Pipeline:**
    * Loads and processes complex financial PDF reports.
    *   Utilizes `SemanticChunker` and HuggingFace Embeddings (`all-MiniLM-L6-v2`) for highly accurate text vectorization.
    *   Implements a similarity score threshold retriever to eliminate hallucinations and ensure strict data grounding.
*   **Cost & Performance Optimization:** Caches the FAISS vector database locally (`faiss_db/`). The system only processes the PDF once, significantly reducing startup time and embedding API costs.
*   **Interactive UI:** Built with Streamlit, featuring a conversational chat interface with session memory.

## 🗂️ Project Structure

```text
FINANCIAL_RAG_AGENT/
├── data/
│   └── report.PDF         # Input directory for financial reports
├── faiss_db/
│   ├── index.faiss        # Local FAISS vector database (auto-generated)
│   └── index.pkl
├── .env                   # Environment variables (API Keys)
├── app.py                 # Main Streamlit application and Agent logic
└── requirements.txt       # Project dependencies
```

## 🛠️ Tech Stack
*   **Framework:** LangChain (Core, Community, Groq, HuggingFace Integrations).
* **LLM:** Llama-3.3-70B (via Groq API) for high-speed, accurate reasoning.
* **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (Local inference, 100% free).
* **Vector Database:** FAISS (Facebook AI Similarity Search).
* **Data Sources:** PyPDF, yfinance.
* **Frontend:** Streamlit.

## 🚀 Installation & Setup
### 1. Clone the repository:
```
git clone [https://github.com/vinhvo2580/Financial_RAG_Agent.git](https://github.com/vinhvo2580/Financial_RAG_Agent.git)
cd Financial_RAG_Agent
```
### 2. Install dependencies:
```
pip install -r requirements.txt
```
### 3. Environment Setup:
Create a `.env` file in the root directory and add your Groq API Key:
```
GROQ_API_KEY=gsk_your_api_key_here
```
### 4. Add Data:
Place a valid, text-searchable financial report (e.g., Annual Report, 10-K) into the `data/` folder.

## 🎮 Usage
Run the Streamlit application:
```
streamlit run app.py
```
Example Queries to test the Agent:
*   Stock Tool: "What is the current stock price of Apple (AAPL) and Tesla (TSLA)?"

*   RAG Tool: "Based on the report, what is the company's total revenue for this quarter?"

*   Combined: "Compare the current stock price of AAPL with the financial outlook mentioned in the PDF."

## 👤 Author
Võ Quang Vinh
