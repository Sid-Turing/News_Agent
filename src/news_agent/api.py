from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore
from news_agent.news_agent import overall_workflow

store = InMemoryStore()
news_agent = overall_workflow.compile(store=store)

app = FastAPI(title="News Agent API")


class PromptRequest(BaseModel):
    prompt: str


class PromptResponse(BaseModel):
    response: str


@app.post("/chat", response_model=PromptResponse)
async def chat(request: PromptRequest):
    result = await news_agent.ainvoke({"messages": [HumanMessage(content=request.prompt)]})
    last_message = result["messages"][-1]
    return PromptResponse(response=last_message.content)
