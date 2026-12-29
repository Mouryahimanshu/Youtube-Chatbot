from youtube_transcript_api import YouTubeTranscriptApi,TranscriptsDisabled
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

from dotenv import load_dotenv
load_dotenv()



llm = ChatGroq(model="openai/gpt-oss-120b")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

parser = StrOutputParser()


# video_id = "https://www.youtube.com/watch?v=pSVk-5WemQ0&list=PLKnIA16_RmvaTbihpo4MtzVm4XOQa0ER0"

video_id = "pSVk-5WemQ0"


try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id, languages=["hi"])
    transcript = " ".join(chunk.text for chunk in transcript_list)
except TranscriptsDisabled:
    print("No captions available for this video.")
except NoTranscriptFound:
    print("English transcript not available.")
    
    
splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks = splitter.create_documents([transcript])

vector_store = FAISS.from_documents(chunks,embeddings)

retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4})

prompt = PromptTemplate(
    template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.

        {context}
        Question: {question}
    """,
    input_variables = ['context', 'question']
)

def formate_docs(retriever_docs):
    context_text = "\n\n".join(doc.page_content for doc in retriever_docs)
    return context_text

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(formate_docs),
    'question':RunnablePassthrough()
})

main_chain = parallel_chain | prompt | llm | parser

result = main_chain.invoke('what is gen ai.')

print(result)