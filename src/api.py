from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.rag import answer
from src.retriever import Retriever

app = FastAPI(title="Paper QA")

retriever = Retriever()


class Question(BaseModel):
    question: str = Field(min_length=3)


class Source(BaseModel):
    file: str
    page: int


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@app.post("/ask", response_model=Answer)
def ask(q: Question):
    return answer(q.question, retriever)