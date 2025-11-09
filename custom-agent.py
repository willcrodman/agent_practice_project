from __future__ import annotations

import os
import json
from typing import Literal, Union

from dotenv import load_dotenv
from pydantic import BaseModel
from openai import OpenAI
from translator import translate_text
from calculator import evaluate_expression

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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


SYSTEM_PROMPT = """
You are an assistant that ALWAYS responds with a single JSON object.

The JSON MUST match this schema:

AgentResponse:
- message: string  // what to say to the end user
- action: object   // optional follow-up action, one of:
    - {"type": "none"}
    - {"type": "calculate", "expression": string}
    --> write the expression to be calculated for the user
    --> always use this to calculate the answer to math problems
    - {"type": "translate", "text": string, "target_language": string}
    --> "text" is the original text to translate
    --> "target_language" MUST be a valid language code like "es", "fr", "de", "en"

Rules:
- Always include "message".
- Always include "action".
- If no follow-up is needed, use: {"type": "none"}.
- Do NOT add any extra top-level fields.
- Do NOT wrap the JSON in backticks or any other text.
- The entire response MUST be valid JSON.
"""


def call_llm(user_input: str) -> str:
    
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ],
    )

    content = completion.choices[0].message.content
    return content

user_input = input("Enter your query: ")
raw_json = call_llm(user_input)

print("\nRaw JSON from model:\n")
print(raw_json)
print()

data = json.loads(raw_json)
parsed = AgentResponse(**data)

print("Message:")
print(parsed.message)
print()

action = parsed.action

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