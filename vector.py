from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os 
import pandas as pd

data = pd.read_csv("realistic_restaurant_reviews.csv")
embaddings = OllamaEmbeddings(model="mxbai-embed-large")

db_loacation = "./chroma_langchain_db"
add_docs = not os.path.exists(db_loacation)

if add_docs:
    documents=[]
    ids=[]
    for i, row in data.iterrows():
        document=Document(
            page_content=row["Title"] + "" + row["Review"],
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id= str(i)
        )
        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_loacation,
    embedding_function=embaddings
)

if add_docs:
    vector_store.add_documents(documents=documents, ids=ids)

retriver = vector_store.as_retriever(
    search_kwargs={"k": 5}
)