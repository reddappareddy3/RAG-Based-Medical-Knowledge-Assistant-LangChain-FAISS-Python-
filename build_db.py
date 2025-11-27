# combine_pdf_db.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

# 1️⃣ Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# 2️⃣ FAISS DB path
db_path = r"C:\Users\mollu\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Python 3.13\medicine\pdf_vector_db"

# Ensure directory exists
db_dir = os.path.dirname(db_path)
if not os.path.exists(db_dir):
    os.makedirs(db_dir)

# 3️⃣ Load existing FAISS DB (if it exists)
if os.path.exists(db_path):
    vectorstore = FAISS.load_local(
        db_path,
        embeddings,
        allow_dangerous_deserialization=True  # Required to load pickle safely
    )
    print("Existing FAISS DB loaded.")
else:
    vectorstore = None
    print("No existing FAISS DB found. A new one will be created.")

# 4️⃣ Ask user if they want to add a new PDF
new = input("Do you want to add a new PDF? (yes/no): ").strip().lower()

if new == "yes":
    pdf_file = input("Enter the path to the PDF file: ").strip()
    pdf_file = os.path.abspath(pdf_file)  # Normalize path

    # Check if PDF exists
    if not os.path.exists(pdf_file):
        print(f"Error: File '{pdf_file}' does not exist.")
    else:
        # 5️⃣ Load PDF
        new_loader = PyPDFLoader(pdf_file)
        new_documents = new_loader.load()

        # 6️⃣ Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        new_chunks = splitter.split_documents(new_documents)

        # 7️⃣ Add new chunks to existing DB or create new FAISS DB
        if vectorstore:
            vectorstore.add_documents(new_chunks)
        else:
            vectorstore = FAISS.from_documents(new_chunks, embeddings)

        # 8️⃣ Save updated DB
        vectorstore.save_local(db_path)
        print(f"PDF '{pdf_file}' added to FAISS DB successfully!")
else:
    print("No new PDF added. FAISS DB unchanged.")




# # build_db.py
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# # Load PDF
# loader = PyPDFLoader("The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf")
# documents = loader.load()

# # Split
# splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# chunks = splitter.split_documents(documents)

# # Embeddings
# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2",
#     model_kwargs={"device": "cpu"})

# # Create FAISS vector DB
# vectorstore = FAISS.from_documents(chunks, embeddings)
# vectorstore.save_local("pdf_vector_db")

# print("FAISS DB build complete!")
