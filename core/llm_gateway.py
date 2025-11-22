from langchain_ollama import ChatOllama
from enum import Enum

class ModelType(Enum):
    LLAMA = "llama3.2:latest"
    GEMINI = "gemma3:4b"
    MISTRAL = "mistral:7b-instruct"

# Initialize the Ollama model
def get_llm(model_name:ModelType)->ChatOllama:
    llm = ChatOllama(
        model=model_name, 
        temperature=0., 
        seed=42, 
        )
    return llm

# initalize an agent that has access to tools
def initialize_agent(tools, llm):
    from langchain.agents import initialize_agent
    from langchain.agents.agent_types import AgentType

    agent = initialize_agent(
        tools, 
        llm, 
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, 
        verbose=True
        )
    return agent