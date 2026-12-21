
import os
import json
import uuid
import sqlite3
import secrets
from pathlib import Path
from functools import wraps
from datetime import datetime, timezone

import cv2
from PIL import Image
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, abort
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from ultralytics import YOLO


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "visionlens.db"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
DETECTION_FOLDER = BASE_DIR / "static" / "detections"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
DETECTION_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_SIZE = 8 * 1024 * 1024

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "change-this-secret-key-before-deployment"
)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

model = None


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db():

    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            image_name TEXT,
            result_image TEXT,
            total_objects INTEGER,
            unique_categories INTEGER,
            average_confidence REAL,
            detections TEXT,
            created_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    # Migrate an existing database created by the earlier
    # history-only version of VisionLens AI.
    columns = connection.execute(
        "PRAGMA table_info(detection_history)"
    ).fetchall()

    column_names = [column["name"] for column in columns]

    if "user_id" not in column_names:
        connection.execute(
            "ALTER TABLE detection_history ADD COLUMN user_id INTEGER"
        )

    connection.commit()
    connection.close()


init_db()


# --------------------------------------------------
# SECURITY AND LOGIN HELPERS
# --------------------------------------------------

@app.before_request
def prepare_csrf_token():
    session.setdefault("csrf_token", secrets.token_hex(32))


def validate_csrf():
    submitted = request.form.get("csrf_token", "")
    stored = session.get("csrf_token", "")

    if not stored or not secrets.compare_digest(submitted, stored):
        abort(400, description="Invalid security token. Please try again.")


def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


@app.context_processor
def inject_user():
    return {
        "current_username": session.get("username"),
        "csrf_token": session.get("csrf_token")
    }


# --------------------------------------------------
# YOLO MODEL
# --------------------------------------------------

def get_model():

    global model

    if model is None:
        model = YOLO("yolo26n.pt")

    return model


# --------------------------------------------------
# IMAGE HELPERS
# --------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def remove_file(relative_path):

    if not relative_path:
        return

    try:
        path = (BASE_DIR / "static" / relative_path).resolve()
        static_root = (BASE_DIR / "static").resolve()

        if path.is_relative_to(static_root) and path.is_file():
            path.unlink()

    except (OSError, ValueError):
        pass


# --------------------------------------------------
# HOME AND OBJECT DETECTION
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
@login_required
def home():

    detection_result = None

    if request.method == "POST":

        validate_csrf()

        uploaded_file = request.files.get("image")

        if not uploaded_file or not uploaded_file.filename:
            flash("Please select an image.", "warning")
            return redirect(url_for("home"))

        if not allowed_file(uploaded_file.filename):
            flash("Upload JPG, JPEG, PNG or WEBP images only.", "danger")
            return redirect(url_for("home"))

        extension = uploaded_file.filename.rsplit(".", 1)[1].lower()

        unique_name = f"{uuid.uuid4().hex}.{extension}"
        original_path = UPLOAD_FOLDER / unique_name

        result_name = f"detected_{uuid.uuid4().hex}.jpg"
        result_path = DETECTION_FOLDER / result_name

        try:

            # Validate that the uploaded file is a real image.
            uploaded_file.stream.seek(0)

            with Image.open(uploaded_file.stream) as image:
                image.verify()

            uploaded_file.stream.seek(0)
            uploaded_file.save(original_path)

            # Load YOLO and perform detection.
            detector = get_model()
            results = detector.predict(
                source=str(original_path),
                conf=0.25,
                verbose=False
            )

            result = results[0]

            # Save annotated image.
            annotated_image = result.plot()

            if not cv2.imwrite(str(result_path), annotated_image):
                raise RuntimeError("Could not save detection image.")

            detections = []

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                class_name = result.names[class_id]

                detections.append({
                    "name": class_name,
                    "confidence": round(confidence * 100, 2)
                })

            total_objects = len(detections)

            categories = sorted({
                item["name"] for item in detections
            })

            unique_categories = len(categories)

            average_confidence = (
                sum(item["confidence"] for item in detections)
                / total_objects
                if total_objects else 0
            )

            # Category-wise counts.
            category_counts = {}

            for item in detections:
                name = item["name"]
                category_counts[name] = (
                    category_counts.get(name, 0) + 1
                )

            category_data = [
                {
                    "name": name,
                    "count": count
                }
                for name, count in sorted(category_counts.items())
            ]

            # Save the detection to SQLite.
            connection = get_db()

            connection.execute("""
                INSERT INTO detection_history (
                    user_id,
                    image_name,
                    result_image,
                    total_objects,
                    unique_categories,
                    average_confidence,
                    detections,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session["user_id"],
                unique_name,
                result_name,
                total_objects,
                unique_categories,
                round(average_confidence, 2),
                json.dumps(detections),
                datetime.now(timezone.utc).isoformat()
            ))

            connection.commit()
            connection.close()

            detection_result = {
                "original_image": unique_name,
                "result_image": result_name,
                "total_objects": total_objects,
                "unique_categories": unique_categories,
                "average_confidence": round(average_confidence, 2),
                "categories": category_data,
                "detections": detections
            }

            flash("Object detection completed successfully!", "success")

        except Exception as error:

            remove_file(f"uploads/{unique_name}")
            remove_file(f"detections/{result_name}")

            app.logger.exception("Detection failed")

            flash(
                f"Detection failed: {str(error)}",
                "danger"
            )

            return redirect(url_for("home"))

    return render_template(
        "index.html",
        result=detection_result
    )


# --------------------------------------------------
# USER REGISTRATION
# --------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        validate_csrf()

        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            flash("All fields are required.", "warning")
            return redirect(url_for("register"))

        if len(username) > 50:
            flash("Username must be 50 characters or fewer.", "warning")
            return redirect(url_for("register"))

        if len(email) > 254 or "@" not in email:
            flash("Enter a valid email address.", "warning")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.", "warning")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("register"))

        connection = get_db()

        try:

            connection.execute("""
                INSERT INTO users (
                    username, email, password, created_at
                )
                VALUES (?, ?, ?, ?)
            """, (
                username,
                email,
                generate_password_hash(password),
                datetime.now(timezone.utc).isoformat()
            ))

            connection.commit()

            flash("Account created! You can now log in.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash("This email is already registered.", "danger")

        finally:
            connection.close()

    return render_template("register.html")


# --------------------------------------------------
# USER LOGIN
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        validate_csrf()

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        connection = get_db()

        user = connection.execute("""
            SELECT * FROM users WHERE email = ?
        """, (email,)).fetchone()

        connection.close()

        if user and check_password_hash(user["password"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["csrf_token"] = secrets.token_hex(32)

            flash("Welcome back!", "success")
            return redirect(url_for("home"))

        flash("Incorrect email or password.", "danger")

    return render_template("login.html")


# --------------------------------------------------
# LOGOUT
# --------------------------------------------------

@app.route("/logout", methods=["POST"])
@login_required
def logout():

    validate_csrf()

    session.clear()

    flash("You have logged out successfully.", "success")

    return redirect(url_for("login"))


# --------------------------------------------------
# DETECTION HISTORY
# --------------------------------------------------

@app.route("/history")
@login_required
def history():

    connection = get_db()

    records = connection.execute("""
        SELECT *
        FROM detection_history
        WHERE user_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    connection.close()

    history_records = []

    for record in records:

        item = dict(record)

        try:
            item["detections"] = json.loads(
                item["detections"] or "[]"
            )
        except (ValueError, TypeError):
            item["detections"] = []

        history_records.append(item)

    return render_template(
        "history.html",
        records=history_records
    )


# --------------------------------------------------
# DELETE HISTORY RECORD
# --------------------------------------------------

@app.route("/delete-history/<int:record_id>", methods=["POST"])
@login_required
def delete_history(record_id):

    validate_csrf()

    connection = get_db()

    record = connection.execute("""
        SELECT * FROM detection_history
        WHERE id = ? AND user_id = ?
    """, (
        record_id,
        session["user_id"]
    )).fetchone()

    if not record:
        connection.close()
        abort(404)

    connection.execute("""
        DELETE FROM detection_history
        WHERE id = ? AND user_id = ?
    """, (
        record_id,
        session["user_id"]
    ))

    connection.commit()
    connection.close()

    remove_file(f"uploads/{record['image_name']}")
    remove_file(f"detections/{record['result_image']}")

    flash("Detection record deleted.", "success")

    return redirect(url_for("history"))


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    flash("Image is too large. Maximum size is 8 MB.", "danger")

    return redirect(url_for("home"))


@app.errorhandler(400)
def bad_request(error):

    return render_template(
        "login.html",
        error_message=error.description
    ), 400


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
