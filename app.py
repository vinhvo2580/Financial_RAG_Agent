import streamlit as st
import yfinance as yf
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.tools import tool, create_retriever_tool
from langchain_classic.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()


st.set_page_config(page_title="Financial RAG Agent", page_icon="📈")
st.title("Trợ lý AI Phân tích Tài chính (RAG & yfinance)")

MARKDOWN_SEPARATORS = [
    "\n#{1,6} ",
    "```\n",
    "\n\\*\\*\\*+\n",
    "\n---\n",
    "\n___+\n",
    "\n\n",
    " ",
    "",
]

@tool
def get_stock_price(ticker: str) -> str:
    """Sử dụng yfinance để lấy thông tin cổ phiếu dựa trên mã cổ phiếu."""
    try:
        stock = yf.Ticker(ticker)
        price = stock.info.get('currentPrice', 'N/A')
        currency = stock.info.get('currency', 'N/A')
        return f"Giá cổ phiếu hiện tại của mã {ticker} là {price} {currency}."
    except Exception as e:
        return f"Lỗi khi tra cứu mã {ticker}: {str(e)}"

@st.cache_resource
def setup_rag_tool():
    # pdf_path = ".data/20260429_VNM_BCTC_DA_SOAT_XET_Q1_2026_RIENG_VN_920896fa41.pdf"
    # if not os.path.exists(pdf_path):
    #     return None
    data_dir = "./data"
    db_dir = "./faiss_db"
    if not os.path.exists(data_dir):
        return None
    
    # embeddings = OpenAIEmbeddings(
    #     model = "text-embedding-3-small"
    # )
    
    embeddings = HuggingFaceEmbeddings(
        model_name = "all-MiniLM-L6-v2"
    )
    
    if os.path.exists(db_dir):
        vectorstore = FAISS.load_local(
            db_dir, 
            embeddings, 
            allow_dangerous_deserialization = True
            )
    else:
        loader = DirectoryLoader(
            path = data_dir,
            glob = "**/*.pdf",
            loader_cls = PyPDFLoader,
            show_progress = True,
            use_multithreading = True
        )
        pages = loader.load()
        if not pages:
            return None
            
        # text_splitter = RecursiveCharacterTextSplitter(
        #     chunk_size = 600, 
        #     chunk_overlap = 150,
        #     add_start_index = True,
        #     strip_whitespace = True,
        #     separators = MARKDOWN_SEPARATORS,
        # )
        text_splitter = SemanticChunker(
            embeddings = embeddings,
            breakpoint_threshold_amount=0.85
        )
    
        docs = text_splitter.split_documents(pages)
        if not docs:
            st.warning("Đã đọc được file PDF nhưng không tìm thấy chữ nào (có thể đây là file PDF dạng ảnh scan). RAG đã bị vô hiệu hóa.")
            return None

        vectorstore = FAISS.from_documents(
            documents = docs,
            embedding = embeddings,
            distance_strategy = DistanceStrategy.COSINE
        )
        vectorstore.save_local(db_dir)
    
    retriever = vectorstore.as_retriever(
        search_type = "similarity_score_threshold",
        search_kwargs = {"k": 6, "score_threshold": 0.15}
    )
    
    rag_tool = create_retriever_tool(
        retriever,
        "search_financial_reports",
        "Tìm kiếm thông tin trong các báo cáo tài chính PDF."
    )
    return rag_tool

rag_tool  = setup_rag_tool()

tools = [get_stock_price]
if rag_tool:
    tools.append(rag_tool)
else:
    st.warning("Không tìm thấy thư mục 'data' hoặc không có tệp PDF nào. Công cụ RAG sẽ không khả dụng.")

# llm = HuggingFaceEndpoint(
#     repo_id = "meta-llama/Meta-Llama-3-8B-Instruct",
#     task="text-generation",
#     max_new_tokens=512,
#     temperature=0,
#     huggingfacehub_api_token=os.getenv("HF_TOKEN")
# )
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Bạn là một trợ lý phân tích tài chính nghiêm ngặt. Hãy sử dụng các công cụ được cấp để trả lời bằng tiếng Việt.\n"
    "QUY TẮC KHI ĐỌC BÁO CÁO (PDF):\n"
    "1) CHỈ sử dụng dữ liệu từ công cụ 'search_financial_reports' để trả lời các câu hỏi về tài liệu.\n"
    "2) KHÔNG tự bịa số liệu. Nếu tài liệu không có, hãy nói: 'Tôi không tìm thấy thông tin này trong báo cáo'.\n"
    "3) Luôn trích dẫn nguồn khi lấy số liệu từ PDF.\n"
    "QUY TẮC KHI XEM GIÁ CỔ PHIẾU:\n"
    "Luôn sử dụng công cụ 'get_stock_price' khi người dùng hỏi về giá thị trường hiện tại."
    ),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Hỏi tôi về giá cổ phiếu hoặc thông tin trong báo cáo tài chính..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("AI đang phân tích và tra cứu dữ liệu..."):
            try:
                response = agent_executor.invoke({"input": prompt})
                answer = response["output"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Có lỗi xảy ra: {e}")

