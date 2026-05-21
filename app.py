import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

st.title("Context-Aware RAG Chatbot")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

# Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.write(content)

# User input
user_question = st.chat_input(
    "Ask something..."
)

if user_question:

    st.session_state.messages.append(
        ("user", user_question)
    )

    docs = vectorstore.similarity_search(
        user_question,
        k=2
    )

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    answer = f"""
Answer based on retrieved context:

{context}
"""

    st.session_state.messages.append(
        ("assistant", answer)
    )

    st.rerun()