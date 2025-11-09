from __future__ import annotations

import os
from typing import Literal, Union
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from translator import translate_text
from calculator import evaluate_expression

# 1) Load environment variables
load_dotenv()

# 2) Define your schema
class NoneAction(BaseModel):
    type: Literal["none"]

class CalculateAction(BaseModel):
    type: Literal["calculate"]
    expression: str

class TranslateAction(BaseModel):
    type: Literal["translate"]
    text: str
    target_language: str

Action = Union[NoneAction, CalculateAction, TranslateAction]

class AgentResponse(BaseModel):
    message: str
    action: Action


# 3) Initialize the LLM client
# LangChain will automatically pick up OPENAI_API_KEY from environment
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)

# Use structured output with your Pydantic model
structured_llm = llm.with_structured_output(AgentResponse)

# 4) Create prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You respond ONLY with JSON matching the AgentResponse schema."),
        ("user", "{input}"),
    ]
)

# Compose prompt + model into a chain
chain = prompt | structured_llm

# 5) Run the chain
user_input = input("Enter your query: ")
resp: AgentResponse = chain.invoke({"input": user_input})

# 6) Display results
print("\nMessage:")
print(resp.message)
print()

action = resp.action

if isinstance(action, NoneAction):
    print("No action")
    
elif isinstance(action, TranslateAction):
    print("Action: translate")
    print("Text to translate:", action.text)
    print("Target language:", action.target_language)

    translated = translate_text(action.text, action.target_language)

    print("Translated text:", translated)
    
elif isinstance(action, CalculateAction):
    print("Action: calculate")
    print("Expression:", action.expression)
    
    result = evaluate_expression(action.expression)
    print("Result:", result)