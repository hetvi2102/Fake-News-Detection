from flask import Flask, render_template, request, redirect, session, Response, url_for
import json
import random
import csv
import io
import os

import pickle
from flask_mail import Mail, Message
from newspaper import Article
from deep_translator import GoogleTranslator


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")


# =========================================================
# EMAIL CONFIGURATION
# =========================================================

app.config["MAIL_SERVER"] = "smtp.gmail.com"
app.config["MAIL_PORT"] = 587
app.config["MAIL_USE_TLS"] = True

# Keep your actual email/password here only if you are
# running this locally.
app.config["MAIL_USERNAME"] = os.environ.get("MAIL_USERNAME")
app.config["MAIL_PASSWORD"] = os.environ.get("MAIL_PASSWORD")

mail = Mail(app)


# =========================================================
# BART ZERO-SHOT CLASSIFIER
# =========================================================

# LOAD MACHINE LEARNING MODEL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)


# =========================================================
# JSON FUNCTIONS
# =========================================================

def load_json(file):
    try:
        with open(file, "r", encoding="utf-8") as f:
            return json.load(f)

    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_json(file, data):
    with open(file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# =========================================================
# EXTRACT NEWS FROM URL
# =========================================================

def extract_news_from_url(url):
    try:

        article = Article(url)

        article.download()
        article.parse()

        title = article.title or ""
        text = article.text or ""

        if title and text:
            return title + "\n\n" + text

        return title or text

    except Exception:
        return None


# =========================================================
# TRANSLATE NEWS TO ENGLISH
# =========================================================

def translate_to_english(text):

    try:

        translated = GoogleTranslator(
            source="auto",
            target="en"
        ).translate(text)

        return translated

    except Exception:
        return text


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return redirect(url_for("login"))


# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        users = load_json("users.json")

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        email = request.form.get("email", "").strip()

        if not username or not password or not email:

            return render_template(
                "register.html",
                error="Please fill all fields."
            )

        if username in users:

            return render_template(
                "register.html",
                error="User already exists."
            )

        users[username] = {
            "password": password,
            "email": email
        }

        save_json("users.json", users)

        return redirect(url_for("login"))

    return render_template("register.html")


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        users = load_json("users.json")

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if (
            username in users
            and users[username].get("password") == password
        ):

            session["user"] = username

            return redirect(url_for("dashboard"))

        return render_template(
            "login.html",
            error="Invalid credentials."
        )

    return render_template("login.html")


# =========================================================
# FORGOT PASSWORD
# =========================================================

@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():

    if request.method == "POST":

        users = load_json("users.json")

        email = request.form.get("email", "").strip()

        username = None

        for user in users:

            if users[user].get("email") == email:

                username = user
                break

        if username:

            otp = str(random.randint(1000, 9999))

            session["otp"] = otp
            session["reset_user"] = username

            try:

                msg = Message(
                    "OTP for Password Reset",
                    sender=app.config["MAIL_USERNAME"],
                    recipients=[email]
                )

                msg.body = f"Your OTP is {otp}"

                mail.send(msg)

                return redirect(url_for("verify_otp"))

            except Exception as e:

                print("Email error:", e)

                return render_template(
                    "forgot_password.html",
                    error="Unable to send OTP."
                )

        return render_template(
            "forgot_password.html",
            error="Email not found."
        )

    return render_template("forgot_password.html")


# =========================================================
# VERIFY OTP
# =========================================================

@app.route("/verify_otp", methods=["GET", "POST"])
def verify_otp():

    if request.method == "POST":

        entered_otp = request.form.get("otp", "")

        if entered_otp == session.get("otp"):

            return redirect(url_for("reset_password"))

        return render_template(
            "verify_otp.html",
            error="Invalid OTP."
        )

    return render_template("verify_otp.html")


# =========================================================
# RESET PASSWORD
# =========================================================

@app.route("/reset_password", methods=["GET", "POST"])
def reset_password():

    if "reset_user" not in session:

        return redirect(url_for("forgot_password"))

    if request.method == "POST":

        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        if not new_password or not confirm_password:

            return render_template(
                "reset_password.html",
                error="Please fill all fields."
            )

        if new_password != confirm_password:

            return render_template(
                "reset_password.html",
                error="Passwords do not match."
            )

        username = session["reset_user"]

        users = load_json("users.json")

        if username not in users:

            return redirect(url_for("login"))

        users[username]["password"] = new_password

        save_json("users.json", users)

        session.pop("reset_user", None)
        session.pop("otp", None)

        return redirect(url_for("login"))

    return render_template("reset_password.html")


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():

    # -----------------------------------------------------
    # LOGIN CHECK
    # -----------------------------------------------------

    if "user" not in session:

        return redirect(url_for("login"))


    # -----------------------------------------------------
    # USER DATA
    # -----------------------------------------------------

    user = session["user"]

    users = load_json("users.json")

    history = load_json("history.json")

    history.setdefault(user, [])


    # -----------------------------------------------------
    # CURRENT RESULT VARIABLES
    # -----------------------------------------------------

    result = None
    confidence = 0
    reason = ""

    text = ""
    translated_text = ""


    # =====================================================
    # ANALYZE NEWS
    # =====================================================

    if request.method == "POST":

        text = request.form.get(
            "news_text",
            ""
        ).strip()

        url = request.form.get(
            "news_url",
            ""
        ).strip()


        # -------------------------------------------------
        # URL EXTRACTION
        # -------------------------------------------------

        if url:

            extracted = extract_news_from_url(url)

            if extracted:

                text = extracted

            else:

                result = "ERROR"

                confidence = 0

                reason = "Unable to extract article."


        # -------------------------------------------------
        # NEWS CLASSIFICATION
        # -------------------------------------------------

        if text and result != "ERROR":

            # Translate to English
            translated_text = translate_to_english(text)

            tl = translated_text.lower()


            # -------------------------------------------------
            # BART PREDICTION
            # -------------------------------------------------

            input_vector = vectorizer.transform([translated_text])
            prediction = model.predict(input_vector)[0]

            probabilities = model.predict_proba(input_vector)[0]
            classes = list(model.classes_)

            rs = probabilities[classes.index(1)]
            fs = probabilities[classes.index(0)]

            # -------------------------------------------------
            # FAKE NEWS PATTERNS
            # -------------------------------------------------

            fake_patterns = [

                "click here",
                "earn money",
                "100% guaranteed",
                "urgent share",
                "lottery winner",
                "government is giving",
                "free recharge",
                "bank account",
                "aadhaar",
                "claim now",
                "share this message",
                "forward this",
                "limited offer",
                "win cash",
                "otp",
                "investment scheme",
                "double your money",
                "miracle cure"

            ]


            # -------------------------------------------------
            # TRUSTED NEWS DOMAINS
            # -------------------------------------------------

            trusted_domains = [

                "bbc.com",
                "reuters.com",
                "apnews.com",
                "thehindu.com",
                "indianexpress.com",
                "hindustantimes.com",
                "ndtv.com",
                "timesofindia.com"

            ]


            # -------------------------------------------------
            # DECISION
            # -------------------------------------------------

            if any(
                word in tl
                for word in fake_patterns
            ):

                result = "FAKE"

                confidence = 96

                reason = (
                    "Scam or clickbait keywords detected."
                )


            elif (
                url
                and any(
                    site in url.lower()
                    for site in trusted_domains
                )
            ):

                result = "REAL"

                confidence = 95

                reason = (
                    "Trusted news website."
                )


            elif abs(rs - fs) < 0.10:

                result = "UNCERTAIN"

                confidence = round(
                    max(rs, fs) * 100,
                    2
                )

                reason = (
                    "Model confidence is too close."
                )


            elif fs > rs:

                result = "FAKE"

                confidence = round(
                    fs * 100,
                    2
                )

                reason = (
                    "Transformer model predicts fake news."
                )


            else:

                result = "REAL"

                confidence = round(
                    rs * 100,
                    2
                )

                reason = (
                    "Transformer model predicts real news."
                )


            # -------------------------------------------------
            # SAVE SEARCH HISTORY
            # -------------------------------------------------

            history[user].append({

                "news": text,

                "translated_news": translated_text,

                "result": result,

                "confidence": confidence,

                "reason": reason

            })


            save_json(
                "history.json",
                history
            )


    # =====================================================
    # OVERALL STATISTICS
    # =====================================================

    real = sum(
        1
        for item in history[user]
        if item.get("result") == "REAL"
    )


    fake = sum(
        1
        for item in history[user]
        if item.get("result") == "FAKE"
    )


    total = len(history[user])


    # -----------------------------------------------------
    # ACCURACY
    # -----------------------------------------------------
    #
    # This keeps your existing dashboard calculation.
    # It counts REAL predictions as successful.
    # -----------------------------------------------------

    accuracy = round(
        real / total * 100,
        2
    ) if total else 0


    # =====================================================
    # RENDER DASHBOARD
    # =====================================================

    return render_template(

        "dashboard.html",

        user=user,

        email=users.get(user, {}).get(
            "email",
            ""
        ),

        # Newest searches first
        history=history[user][::-1],

        result=result,

        confidence=confidence,

        text=text,

        translated_text=translated_text,

        reason=reason,

        # IMPORTANT:
        # Your pie chart uses these values.
        stats={

            "real": real,

            "fake": fake,

            "total": total,

            "accuracy": accuracy

        }

    )


# =========================================================
# DOWNLOAD SEARCH HISTORY AS CSV
# =========================================================

@app.route("/download_history")
def download_history():

    if "user" not in session:

        return redirect(url_for("login"))


    user = session["user"]

    history = load_json("history.json")

    history.setdefault(
        user,
        []
    )


    output = io.StringIO()

    writer = csv.writer(output)


    # CSV HEADER

    writer.writerow([
        "News",
        "Result",
        "Confidence",
        "Reason"
    ])


    # CSV DATA

    for item in history[user]:

        writer.writerow([

            item.get("news", ""),

            item.get("result", ""),

            item.get("confidence", ""),

            item.get("reason", "")

        ])


    response = Response(

        output.getvalue(),

        mimetype="text/csv"

    )


    response.headers["Content-Disposition"] = (

        f"attachment; filename={user}_history.csv"

    )


    return response


# =========================================================
# CLEAR ALL HISTORY
# =========================================================

@app.route("/delete_history")
def delete_history():

    if "user" not in session:

        return redirect(url_for("login"))


    user = session["user"]

    history = load_json("history.json")

    history.setdefault(
        user,
        []
    )


    # DELETE ALL SEARCHES FOR CURRENT USER

    history[user] = []


    save_json(
        "history.json",
        history
    )


    return redirect(
        url_for("dashboard")
    )


# =========================================================
# DELETE SINGLE HISTORY
# =========================================================

@app.route("/delete_history/<int:index>")
def delete_single_history(index):

    if "user" not in session:

        return redirect(url_for("login"))


    user = session["user"]

    history = load_json("history.json")

    history.setdefault(
        user,
        []
    )


    # Dashboard displays newest first.
    # Therefore reverse the original history
    # before using the displayed index.

    displayed_history = history[user][::-1]


    if 0 <= index < len(displayed_history):

        item = displayed_history[index]


        # Remove the selected item

        history[user].remove(item)


        # Save updated history

        save_json(
            "history.json",
            history
        )


    return redirect(
        url_for("dashboard")
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":
    print("\n====================================")
    print("     FAKE NEWS DETECTION SYSTEM")
    print("====================================")
    print("Flask Server Started Successfully!")
    print("Login URL: http://127.0.0.1:5000/login")
    print("Home URL:  http://127.0.0.1:5000/")
    print("====================================\n")

    app.run(debug=True, host="0.0.0.0", port=5000)

    app.run(
        debug=True
    )