from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import shutil
from dotenv import load_dotenv
import os
import bs4

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")
langsmith_api_key = os.getenv("LANGCHAIN_API_KEY")
langchain_tracking = os.getenv("LANGCHAIN_TRACING_V2")

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["USER_AGENT"] = "rag-langchain-docs/1.0"

REINDEX = False  



urls = [
    "https://docs.langchain.com/oss/python/langchain/retrieval",
    "https://docs.langchain.com/oss/python/langchain/frontend/overview",
    "https://docs.langchain.com/oss/python/langchain/agents",
]
docs = []
for url in urls:
    loader = WebBaseLoader(web_path=url, bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(["main", "article"])
    ))
    
    for doc in loader.lazy_load():
        docs.append(doc)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=openai_api_key
)

if REINDEX:
    shutil.rmtree("./langchain-docs", ignore_errors=True)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./langchain-docs",
    )
else:
    vectorstore = Chroma(
        persist_directory="./langchain-docs",
        embedding_function=embeddings
    )

# quantidade total
print(f"Total de chunks: {len(chunks)}")

# tamanho de cada chunk
tamanhos = [len(chunk.page_content) for chunk in chunks]
print(f"Menor: {min(tamanhos)} chars")
print(f"Maior: {max(tamanhos)} chars")
print(f"Média: {sum(tamanhos) / len(tamanhos):.0f} chars")

# ver alguns chunks aleatórios pra avaliar qualidade visual
#import random
#for chunk in random.sample(chunks, 3):
   # print("---")
   # print(chunk.page_content)
    #print()