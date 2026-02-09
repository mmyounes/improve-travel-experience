from couchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
import requests
import json
from datetime import timedelta
from openai import OpenAI
import database
import os

# -----------------------------
# Couchbase Configuration
# -----------------------------
cluster = database.get_cluster()
booking_collection = database.get_bucket().scope(os.getenv("BOOKINGS_SCOPE")).collection(os.getenv("BOOKINGS_COLLECTION"))
upsell_collection = database.get_bucket().scope(os.getenv("UPSELL_SCOPE")).collection(os.getenv("UPSELL_COLLECTION"))

# -----------------------------
# Capella AI Configuration
# -----------------------------
client = OpenAI(
    api_key=os.getenv("CAPELLA_AI_KEY"),
    base_url=os.getenv("CAPELLA_MODEL_SERVICES_ENDPOINT")
)

# -----------------------------
# Fetch baggage info from Couchbase
# -----------------------------
def fetch_baggage_and_upsell(booking_id: str, upsell_id: str) -> dict:
    booking = booking_collection.get(booking_id).content_as[dict]

    # Carry-on (always exists)
    carry_on_total_kg = (
        booking["baggage"]["carryOn"]["baseKg"]
        + booking["loyalty"].get("carryOnBonusKg", 0)
    )

    baggage_info = {
        "carry_on": {
            "count": booking["baggage"]["carryOn"]["count"],
            "base_kg": booking["baggage"]["carryOn"]["baseKg"],
            "loyalty_bonus_kg": booking["loyalty"].get("carryOnBonusKg", 0),
            "total_kg": carry_on_total_kg
        }
    }

    # Checked bag (optional)
    checked = booking["baggage"].get("checked")
    if checked:
        checked_total_kg_per_bag = (
            checked["baseKgPerBag"]
            + booking["loyalty"].get("checkedBagBonusKgPerBag", 0)
        )
        baggage_info["checked"] = {
            "count": checked["count"],
            "base_kg_per_bag": checked["baseKgPerBag"],
            "loyalty_bonus_kg_per_bag": booking["loyalty"].get("checkedBagBonusKgPerBag", 0),
            "total_kg_per_bag": checked_total_kg_per_bag
        }

    # Upsell (optional)
    try:
        upsell = upsell_collection.get(upsell_id).content_as[dict]
        upsell_info = {
            "product": upsell["product"],
            "additional_bags": 1,
            "weight_per_bag_kg": upsell["weightPerBagKg"],
            "price_usd": upsell["price"]["amount"],
            "currency": upsell["price"]["currency"]
        }
    except Exception:
        upsell_info = None

    return {
        "flight": booking["flight"]["flightNumber"],
        "baggage": baggage_info,
        "upsell": upsell_info
    }


# -----------------------------
# Call Capella AI LLM
# -----------------------------
def call_llm(facts: dict) -> str:
    system_prompt = (
        "You are a travel assistant. "
        "Use ONLY the facts provided below. "
        "Do not invent rules or prices."
        "Be clear, concise, and customer-friendly."
        "Price MUST be in this format $<amount>."
    )

    user_prompt = f"""
Facts:
{json.dumps(facts, indent=2)}

Respond in this format:

For flight <FLIGHT> you get:
• <COUNT> carry-on bag(s) up to <TOTAL_KG>kg
• <COUNT> checked bag(s) up to <TOTAL_KG_PER_BAG>kg each (if checked bags exist)
(mention loyalty bonus weight)
"""
    upsell = facts.get("upsell")
    print(upsell)
    if upsell is not None:
        print("There is an upsell")
        user_prompt += "\nThen politely suggest the upsell. It should be in a form of question like 'Would you like to add ... for ... $?'"

    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL_NAME"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content
