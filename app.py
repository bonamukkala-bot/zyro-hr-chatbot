
import streamlit as st
import os
import re
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

st.set_page_config(page_title="Zyro Dynamics HR Help Desk", page_icon="🏢", layout="centered")
st.title("🏢 Zyro Dynamics HR Help Desk")
st.markdown("Ask any HR policy question. Powered by RAG.")
st.divider()

@st.cache_resource
def load_pipeline():
    pdf_path = "./docs/" if os.path.exists("./docs/") else "./"
    loader = PyPDFDirectoryLoader(pdf_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "fetch_k": 30, "lambda_mult": 0.7}
    )
    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0.1,
        max_tokens=512
    )
    PROMPT_TEMPLATE = (
        "You are a helpful HR assistant for Zyro Dynamics Pvt. Ltd.\\n"
        "Answer the employee question using ONLY the context below.\\n\\n"
        "Rules:\\n"
        "- Be specific and include exact numbers, days, percentages from policy\\n"
        "- If answer not in context, say: I do not have enough information\\n"
        "- Keep answer clear and professional\\n"
        "- Do NOT make up any information\\n\\n"
        "Context:\\n{context}\\n\\n"
        "Question: {question}\\n\\n"
        "Answer:"
    )
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    return retriever, llm, prompt

OUT_OF_SCOPE = [
    r"\\bstock\\b", r"\\bshare price\\b", r"\\binvestment\\b",
    r"\\bcrypto\\b", r"\\bweather\\b", r"\\bsports?\\b",
    r"\\bcricket\\b", r"\\bfootball\\b", r"\\brecipe\\b",
    r"\\bnews\\b", r"\\bpolitics?\\b", r"\\bmovie\\b",
    r"\\bgame\\b", r"\\blottery\\b"
]

HR_KEYWORDS = [
    "leave", "salary", "wfh", "work from home", "remote",
    "policy", "holiday", "appraisal", "performance", "posh",
    "harassment", "travel", "expense", "reimbursement",
    "probation", "onboarding", "separation", "notice period",
    "benefits", "insurance", "maternity", "paternity",
    "conduct", "ethics", "pip", "ctc", "compensation",
    "joining", "resignation", "termination", "employee",
    "hr", "zyro", "company", "office", "bonus", "payroll"
]

REFUSAL = (
    "I am sorry, I can only answer HR-related questions based on "
    "Zyro Dynamics official policy documents. Your question appears "
    "to be outside the scope of HR policies. Please reach out to "
    "hr@zyro.com for other queries."
)

def is_out_of_scope(q):
    ql = q.lower()
    for p in OUT_OF_SCOPE:
        if re.search(p, ql):
            return True
    if not any(kw in ql for kw in HR_KEYWORDS):
        return True
    return False

def ask(question, retriever, llm, prompt):
    if is_out_of_scope(question):
        return REFUSAL, []
    docs = retriever.invoke(question)
    context = "\\n\\n".join(d.page_content for d in docs)
    p = prompt.invoke({"context": context, "question": question})
    answer = StrOutputParser().invoke(llm.invoke(p))
    return answer, docs

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask an HR question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching HR policies..."):
            try:
                retriever, llm, prompt = load_pipeline()
                answer, sources = ask(question, retriever, llm, prompt)
                st.markdown(answer)
                if sources:
                    with st.expander(f"📄 Sources ({len(sources)} chunks used)"):
                        for i, doc in enumerate(sources, 1):
                            src = doc.metadata.get("source", "Unknown")
                            src_name = src.split("/")[-1]
                            st.markdown(f"**Source {i}:** `{src_name}`")
                            st.caption(doc.page_content[:300] + "...")
                            st.divider()
            except Exception as e:
                answer = f"Error: {str(e)}"
                st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    f.write(app_code)

print("app.py fixed and saved!")
