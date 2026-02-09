from openai import OpenAI
import json
import os

client = OpenAI(
    api_key=os.getenv("CAPELLA_AI_KEY"),
    base_url=os.getenv("CAPELLA_MODEL_SERVICES_ENDPOINT")
)

INTENTS = [
    "GREETINGS",
    "BOOKING_DETAILS",
    "BAGGAGE_INFO",
    "FLIGHT_STATUS",
    "LOYALTY_BENEFITS",
    "unknown"
]

def classify_intent(user_message: str) -> str:
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL_NAME"),
        temperature=0,
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]
    )

    content = response.choices[0].message.content

    try:
        parsed = json.loads(content)
        intent = parsed.get("intent", "unknown")
        return intent if intent in INTENTS else "unknown"
    except json.JSONDecodeError:
        return "unknown"


INTENT_SYSTEM_PROMPT = """
You are an intent classifier for a travel assistant.

Classify the user's message into exactly ONE of the following intents:
- GREETINGS
- BOOKING_DETAILS
- BAGGAGE_INFO
- FLIGHT_STATUS
- LOYALTY_BENEFITS
- unknown

Rules:
- Respond with valid JSON only
- Do NOT include explanations
- If the message is unrelated to travel or booking, return "unknown"

JSON format:
{
  "intent": "<intent_name>"
}
"""