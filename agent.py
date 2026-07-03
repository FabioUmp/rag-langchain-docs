from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from ingest import openai_api_key, vectorstore
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    model="gpt-5.4",
    api_key=openai_api_key,
    temperature=0
)


prompt = PromptTemplate(
    template="""você é um especialista em IA que irá responder dúvidas sobre langchain para
    diversos usuários,
    
""", 
input_variables=["context", "question"],
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

qa_chain =(
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt 
    | llm
    | StrOutputParser()


)

def perguntar(pergunta:str) -> None:
    
    resultado = qa_chain.invoke(
        pergunta
    )

    print(resultado)


perguntar("ola, que é você?")