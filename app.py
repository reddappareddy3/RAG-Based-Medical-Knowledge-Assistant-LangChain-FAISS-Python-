import streamlit as st
import os

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

st.set_page_config(page_title="Medical Chatbot", layout="wide")
st.title("🏥 GALE Medical Encyclopedia Chatbot")

os.environ["GOOGLE_API_KEY"] = "AIzaSyBmzKHoGfK--UWYMldvW8i1kF0c4ctihwE"

# Load FAISS instantly
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("pdf_vector_db", embeddings, allow_dangerous_deserialization=True)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    temperature=0
)

prompt = PromptTemplate(
    template="""
Answer ONLY using the context provided.
If context is insufficient, say: "I don’t know based on the provided context."

---------------------
Context:
{context}
---------------------
Question: {question}

Answer:
""",
    input_variables=["context", "question"]
)

question = st.text_input("Ask a medical question:")

if st.button("Search"):
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    final_prompt = prompt.format(context=context, question=question)
    response = llm.invoke(final_prompt)

    st.subheader("Answer:")
    st.write(response.content)
