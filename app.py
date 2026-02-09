from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import uuid
import traceback
import database
from openai import OpenAI
import bags
import rag_logic
import face_recognition
from couchbase.options import QueryOptions
from chat import classify_intent
from couchbase.exceptions import DocumentNotFoundException



app = Flask(__name__)
CORS(app)


face_recognition_scope = os.getenv("FACE_RECOGNITION_SCOPE")
face_recognition_collection = os.getenv("FACE_RECOGNITION_COLLECTION")
cluster = database.get_cluster()
face_collection = database.get_bucket().scope(face_recognition_scope).collection(face_recognition_collection)
session_collection = database.get_bucket().scope(os.getenv("SESSIONS_SCOPE")).collection(os.getenv("SESSIONS_COLLECTION"))


# CAPELLA_AI_KEY = os.getenv("CAPELLA_AI_KEY", "IT_S_A_SECRET")

# client = OpenAI(
#     base_url="https://xbxg79oc1emidd.ai.cloud.couchbase.com/v1", 
#     api_key=CAPELLA_AI_KEY
# )

# try:
#     # One single init() call
#     chain, cluster = rag_logic.init()
    
# except Exception as e:
#     print(f"Application Error: {e}")


def user_accepted(text: str) -> bool:
    return text.strip().lower() in ["yes", "y", "sure", "ok", "please do"]

def user_rejected(text: str) -> bool:
    return text.strip().lower() in ["no", "n", "no thanks", "not now"]


@app.route("/login")
def login():
    return render_template("login.html")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    name = request.form.get("name")
    image_file = request.files.get("image")

    if not name:
        return jsonify({"success": False, "reason": "Name is required"}), 400

    if not image_file:
        return jsonify({"success": False, "reason": "Image is required"}), 400

    
    # Convert image to OpenCV format
    img = face_recognition.convert_image_to_cv2(image_file)

    is_valid, reason = face_recognition.validate_face(img)
    
    if not is_valid:
        print("❌ " + reason)
        return jsonify({
                "success": False,
                "reason": reason
            }), 400

    # ---- EXTRACT EMBEDDING using Facenet512 ----
    emb = face_recognition.generate_embedding(image_file)
    
    # ---- SAVE embedding in CB----
    docId = f"{uuid.uuid4()}_{name}"
    doc = {
        "name": name,
        "embedding": emb
    }
    face_collection.upsert(docId, doc)
    
    return jsonify({
        "success": True,
        "filename": docId
    })


@app.route("/verify")
def verify():
    return render_template("verify.html")

@app.route("/verify", methods=["POST"])
def verify_post():
    image_file = request.files.get("image")
    
    if not image_file:
        return jsonify({"success": False, "reason": "Image is required"}), 400
    
    # Convert image to OpenCV format
    img = face_recognition.convert_image_to_cv2(image_file)

    is_valid, reason = face_recognition.validate_face(img)
    
    if not is_valid:
        print("❌ " + reason)
        return jsonify({
                "success": False,
                "reason": reason
            }), 400
    
    # ---- EXTRACT EMBEDDING using Facenet512 ----
    emb = face_recognition.generate_embedding(image_file)
    
    collection_name = os.getenv("COUCHBASE_BUCKET") + "." + face_recognition_scope + "." + face_recognition_collection
    statement = f"""
        SELECT name, vector_distance(embedding, $vquery, "COSINE") as distance
        FROM {collection_name}
        ORDER BY vector_distance(embedding, $vquery, "COSINE")
        LIMIT 1;
    """
    
    # vector search
    try:
        result = cluster.query(statement, QueryOptions(named_parameters={"vquery": emb}))
        for row in result:
            print(f"Name: {row['name']}, Distance: {row['distance']}")
            if row["distance"] < 0.2:
                return jsonify({
                    "success": True,
                    "reason": f"Welcome, {row['name']}. Please proceed to the lounge."
                })
    except Exception as e:
        traceback.print_exc()
        print(f"\033[91mQuery failed: {e}\033[0m")
        return jsonify({
            "success": False,
            "reason": "Internal server error during verification. Contact Admin."
        }), 500

    
    return jsonify({
        "success": False,
        "reason": "We couldn't verify your access. Please try again or speak with our lounge concierge for assistance."
    })
    


@app.route("/chat", methods=['POST'])
def chat():
    # 1. Get the JSON data from the body
    data = request.json
    
    # get the username
    user_name = data.get('username')
    
    if not user_name:
        return jsonify({"error": "No username provided"}), 400

    # extract the prompt
    prompt = data.get('prompt')
    
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400
    
    # get the unique session ID
    session_id = data.get('session_id')
    
    if not session_id:
        return jsonify({"error": "No session ID provided"}), 400
    
    
    # print the username
    print(f"User: {user_name}")
    
    try:
        # retrieve the session document for the user
        session = session_collection.get(session_id).content_as[dict]
    except DocumentNotFoundException:
        # create a new session if it doesn't exist
        session = {
            "session_id": session_id,
            "username": user_name,
            "status": None,
            "pending_action": None,
            "handoff": None
        }
        session_collection.upsert(session_id, session)
    
    # Handle pending actions first
    if session["status"] == "awaiting_payment_confirmation":
        if user_accepted(prompt):
            session["status"] = "confirm_card"
            session_collection.upsert(session_id, session)
            return jsonify({
                "success": True,
                "response": "Can I use the credit card (ending with 3467) from your profile to purchase the additional baggage allowance?"
            })
        elif user_rejected(prompt):
            session["status"] = None
            session["pending_action"] = None
            session_collection.upsert(session_id, session)
            return jsonify({
                "success": True,
                "response": "No problem. Let me know if you need anything else."
            })
        return jsonify({
            "success": True,
            "response": "Please indicate whether you would like to proceed with the payment or not."
        })
    
    if session["status"] == "confirm_card":
        if user_accepted(prompt):
            session["handoff"] = {
                "agent": "payment_agent",
                "payload": {
                    "username": session["username"],
                    "offer": session["pending_action"]
                }
            }
            print(session["handoff"])
            session["pending_action"] = None
            session["status"] = None
            session_collection.upsert(session_id, session)

            return jsonify({
                "success": True,
                "response": "The additional baggage allowance has been successfully purchased. An email confirmation has been sent to your registered email address."
            })
            
        if user_rejected(prompt):
            session["pending_action"] = None
            session["status"] = None
            session_collection.upsert(session_id, session)
            return jsonify({
                "success": True,
                "response": "No problem. Let me know if you need anything else."
            })
        
        return jsonify({
            "success": True,
            "response": "Please indicate whether you would like to proceed with the payment or not."
        })
    
    # Classify intent
    intent = classify_intent(prompt)
    
    if intent == "unknown":
        return jsonify({
            "success": True,
            "response": "I’m here to help with questions about your booking and travel services (such as baggage, check-in, upgrades, or policies). Please refrain from asking unrelated questions, so I can assist you accurately."
        })
    
    if intent == "GREETINGS":
        return jsonify({
            "success": True,
            "response": f"Hello {user_name}! How can I assist you with your travel plans today?"
        })
    
    if intent == "BAGGAGE_INFO":
        facts = bags.fetch_baggage_and_upsell(f"BOOKING::{user_name}", f"UPSELL::BAGGAGE::EK::{user_name}")
        answer = bags.call_llm(facts)
        
        upsell = facts.get("upsell")
        if upsell:
            session["pending_action"] = upsell
            session["status"] = "awaiting_payment_confirmation"
            session_collection.upsert(session_id, session)
        return jsonify({
            "success": True,
            "response": answer
        })
    
    if intent == "BOOKING_DETAILS":
        return jsonify({
            "success": True,
            "response": "Here are your booking details:\n- Flight: EK202\n- Date: 25th Dec 2025\n- Departure: Dubai (DXB)\n- Arrival: Las Vegas (LAS)\n- Seat: 12A\n"
        })
    
    if intent == "FLIGHT_STATUS":
        return jsonify({
            "success": True,
            "response": "Your flight EK202 is currently on time and scheduled to depart at 3:00 PM from Dubai (DXB) on 25th Dec 2025."
        })
    
    if intent == "LOYALTY_BENEFITS":
        return jsonify({
            "success": True,
            "response": "This functionality is not implemented yet. Please check back later for information on your loyalty benefits and tier status."
        })
    

    # tier_status = rag_logic.get_tier_status(cluster, user_name)
    
    # prompt = f"I'm a {tier_status} member of Emirates, {prompt}"
    # response = rag_logic.query_rag(chain, prompt)

    # return jsonify({
    #         "success": True,
    #         "response": response
    #     })


@app.route('/celeb')
def celeb():
    return render_template('celeb.html')


@app.route('/celeb', methods=['POST'])
def compare_celeb():
    # 1. Get the image from the request
    image_file = request.files.get('photo')
    
    # Convert image to OpenCV format
    img = face_recognition.convert_image_to_cv2(image_file)

    is_valid, reason = face_recognition.validate_face(img)
    
    if not is_valid:
        print("❌ " + reason)
        return jsonify({"error": reason}), 400

    
    # ---- EXTRACT EMBEDDING using Facenet512 ----
    emb = face_recognition.generate_embedding(image_file)
    celeb_bucket = os.getenv("CELEB_BUCKET")
    statement = f"""
        SELECT name, filename, vector_distance(embedding, $vquery, "COSINE") as distance
        FROM {celeb_bucket}
        ORDER BY vector_distance(embedding, $vquery, "COSINE")
        LIMIT 1;
    """
    
    print(statement)
    
    # vector search
    try:
        result = cluster.query(statement, QueryOptions(named_parameters={"vquery": emb}))
        for row in result:
            print(f"Name: {row['name']}, Distance: {row['distance']}")
            return jsonify({
                "celeb_name": row['name'],
                "celeb_image_url": f"/static/images/celeb/{row['filename']}.jpg",
                "distance": row['distance']
            })
    except Exception as e:
        traceback.print_exc()
        print(f"\033[91mQuery failed: {e}\033[0m")
        return jsonify({"error": "Internal server error during verification. Contact Admin."}), 500
    
    return jsonify({"error": "No celebrity match found."}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=True)

