from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from tempfile import NamedTemporaryFile

def run_rag_pipeline(file_obj, question):
    
    with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_obj.read())
        tmp_path = tmp.name

    
    loader = PyMuPDFLoader(tmp_path)
    documents = loader.load()

    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = splitter.split_documents(documents)

    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    
    vectordb = FAISS.from_documents(docs, embeddings)

    
    model_id = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    hf_pipeline = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=300)
    llm = HuggingFacePipeline(pipeline=hf_pipeline)

    
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=vectordb.as_retriever())

    
    answer = qa.run(question)

    
    def is_unrelated(ans):
        ans_clean = ans.strip().lower()
        roman_numerals = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
        return (
            not ans_clean or
            ans_clean in roman_numerals or
            ans_clean.isdigit() or
            len(ans_clean) < 10 or
            "i don't know" in ans_clean or
            "not sure" in ans_clean or
            "unable to" in ans_clean
        )

    
    if is_unrelated(answer):
        return "Content not found."

    return answer
