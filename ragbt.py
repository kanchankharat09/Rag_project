import os
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import VectorStore
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS

groq_api_key=os.getenv('groq_api_key')



# llm model

llm = ChatGroq(
    
    temperature=0,
    groq_api_key='groq_api_key',
    model_name="llama-3.1-8b-instant"
)
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")



faiss_db=FAISS.load_local('faiss_index',embeddings=embeddings,allow_dangerous_deserialization=True)

faiss_db.similarity_search(query='stress')

print('done')

#  using retrieval for similarity search
#  semantic similarity search
retriever=faiss_db.as_retriever(search_type='similarity',search_kwargs={'k':2})

# print(retriever.invoke('i am happy'))


prompt=PromptTemplate(
    template="""
       you are a helpful chatbot assistant,your goal is to identify the emotion of user from the text and
       give answer empathically,solution-based from the provided doc context ONLY, give answer like you are talk like human.
        instructions:
        1.identify the main emotion expressed by user.
        2.then respond with understanding and practical suggestions,encouragement,advice.
        3.keep natural, warm and supportive language.
        4.Answer only from provided docs contex.
         if the user ask from out-off context,just say I don't know


       {context}
       Question:{question}
       output only the chatbots response.
    """,

    input_variable=['context','question']

)

# print('1111')

# join the documents and retrun it into text
def format_docs(retriever_docs):
    context_text='\n\n'.join(doc.page_content for doc in retriever_docs)
    print("$$$$$$$$$$$$$$$")
    print(context_text)
    print("$$$$$$$$$$$$$$$")
    return context_text

print("oooo2")

parallel_chain=RunnableParallel({
   'context': retriever | RunnableLambda(format_docs),
   'question':RunnablePassthrough()
})

print('456756')

parser=StrOutputParser()

chain=(parallel_chain | prompt | llm | parser)


while True:
    print("\n")
    input_q = input("Question: ")
    responce=chain.invoke(input_q)
    print("\t ",responce)
    print("===================================")
