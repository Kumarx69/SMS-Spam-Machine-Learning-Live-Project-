import os
import pickle
import re

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spam_model.pkl")
MAX_CHARS = 2000
LOW, HIGH = 0.30, 0.70  # at or below LOW = looks safe, at or above HIGH = likely spam

EXAMPLES = {
    "Prize message": "WINNER!! You have won a £1000 cash prize. Call 09061701461 now to claim. Offer ends today!",
    "Delivery update": "Your order #48213 has shipped and will arrive by Tuesday. Track it in the app.",
    "Text from a friend": "Hey, are we still meeting at 6? I'll be a few minutes late.",
}

# ---------- Model ----------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Can't find spam_model.pkl. Put it in the same folder as app.py and restart."
    )

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)  # the full pipeline: TF-IDF + classifier

# ---------- Helpers ----------
LINK_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:co|in|com|me|ly|xyz|ink)/\S*)", re.I)
NUMBER_RE = re.compile(r"\b\d{5,}\b")
URGENT = ("urgent", "immediately", "act now", "hurry", "last chance", "expires", "ends today", "limited time")
MONEY = ("win", "won", "winner", "prize", "free", "cash", "reward", "claim", "lottery", "£", "$")
PRIVATE = ("otp", "password", "pin", "kyc", "bank account", "card number", "verify your")


def has_any(text, words):
    return any(re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text) for w in words)


def wording_checks(text):
    """Simple rule-based observations. These are separate from the model's score."""
    t = text.lower()
    found = []
    if LINK_RE.search(text):
        found.append("Contains a link")
    if has_any(t, URGENT):
        found.append("Pushes you to act quickly")
    if has_any(t, MONEY):
        found.append("Mentions money, prizes or free offers")
    if has_any(t, PRIVATE):
        found.append("Asks for personal or bank details")
    if NUMBER_RE.search(text):
        found.append("Includes a long number (phone number or short code)")
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 20 and sum(c.isupper() for c in letters) / len(letters) > 0.4:
        found.append("Uses a lot of capital letters")
    return found


def verdict_for(p_spam):
    if p_spam >= HIGH:
        return "spam", "Likely spam", "Don't reply, tap links or share details."
    if p_spam <= LOW:
        return "safe", "Looks safe", "Nothing here looks like the spam the model has learned."
    return "unsure", "Not sure", "The model is split on this one. Check the sender before you act."


# ---------- Routes ----------
@app.get("/")
def index():
    return render_template("index.html", examples=EXAMPLES, low=int(LOW * 100), high=int(HIGH * 100), max_chars=MAX_CHARS)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("message", "")).strip()

    if not text:
        return jsonify(error="Paste a message first, then press Check message."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"That message is too long. Keep it under {MAX_CHARS} characters."), 400

    p_spam = float(model.predict_proba([text])[0][1])
    tone, label, advice = verdict_for(p_spam)

    return jsonify(
        tone=tone,
        label=label,
        advice=advice,
        pct=round(p_spam * 100),
        notes=wording_checks(text),
        has_link=bool(LINK_RE.search(text)),
    )


if __name__ == "__main__":
    # debug=True is for local use only. Use gunicorn when you deploy.
    app.run(debug=True)