from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

from config.config import load_config
config = load_config()

PERSIST_DIR = config['persist_dir']

def load_vector_store():
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding_model
    )
    return db

def get_retriever():
    db = load_vector_store()
    return db.as_retriever(search_kwargs = {'k' : 3})