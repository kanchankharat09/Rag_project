from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader


# Loading Documents

# pdf loader

loader1 = PyPDFLoader('Emotional Intelligence 2.0 PDF.pdf')
doc1=loader1.load()

loader2 = PyPDFLoader('The Language of Emotions PDF.pdf')
doc2=loader2.load()

all_docs=doc1+doc2



# text splitter

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=500)
chunks=splitter.split_documents(all_docs)


# using hugging face sentence transformer

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# using FAISS vectore_store


faiss_db=FAISS.from_documents(chunks,embeddings)

# saving faiss_db database

faiss_db.save_local("/content/drive/MyDrive/f_db/faiss_index")

