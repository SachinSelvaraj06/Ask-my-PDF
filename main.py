from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from .rag_pipeline import run_rag_pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/ask")
async def ask(file: UploadFile, question: str = Form(...)):
    
    contents = await file.read()
    from io import BytesIO
    pdf_file = BytesIO(contents)

    
    answer = run_rag_pipeline(pdf_file, question)
    return {"answer": answer}
