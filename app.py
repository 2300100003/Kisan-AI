"""
Kisan Scan backend.

- SQLite database at kisan_scan.db (schema in database/schema.sql)
- Uploaded leaf images stored on disk under uploads/YYYY/MM/
- Every scan performed is written as a permanent row in the `scans` table
- Endpoints below expose the database over a small JSON API used by static/index.html
"""
import io
import json
import os
import sqlite3
import uuid
from datetime import datetime

from flask import Flask, g, jsonify, request, send_from_directory
from PIL import Image
import colorsys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "kisan_scan.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

app = Flask(__name__, static_folder="static", static_url_path="")


# ---------------------------------------------------------------- database --
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def ensure_db_ready():
    """Create schema + seed disease reference data if the DB doesn't exist yet."""
    first_run = not os.path.exists(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    with open(os.path.join(BASE_DIR, "database", "schema.sql"), encoding="utf-8") as f:
        conn.executescript(f.read())
    conn.commit()
    if first_run:
        import subprocess
        subprocess.run(["python3", "database/seed_diseases.py"], cwd=BASE_DIR, check=True)
    conn.close()


# ---------------------------------------------------------- image analysis --
def analyze_leaf_image(pil_img: Image.Image):
    """
    Same HSV color-signature heuristic as the client-side JS version, reimplemented
    in Python so the server can analyze uploaded images and store a real result.
    """
    img = pil_img.convert("RGB")
    img.thumbnail((240, 240))  # downsample for speed
    pixels = list(img.getdata())

    counts = {"green": 0, "brown": 0, "yellow": 0, "white": 0, "black": 0, "orange": 0, "other": 0}
    total = 0
    for (r, g_, b) in pixels[::2]:  # sample every 2nd pixel
        h, s, v = colorsys.rgb_to_hsv(r / 255, g_ / 255, b / 255)
        hue = h * 360
        total += 1
        if v < 0.22:
            counts["black"] += 1
        elif s < 0.15 and v > 0.6:
            counts["white"] += 1
        elif 70 <= hue <= 160 and s > 0.18:
            counts["green"] += 1
        elif 15 <= hue <= 40 and s > 0.35 and v < 0.55:
            counts["brown"] += 1
        elif 15 <= hue < 30 and s >= 0.5 and v >= 0.5:
            counts["orange"] += 1
        elif 41 <= hue <= 65 and s > 0.3:
            counts["yellow"] += 1
        else:
            counts["other"] += 1

    total = max(total, 1)
    pct = {k: v / total * 100 for k, v in counts.items()}

    if pct["white"] > 12:
        disease = "powdery_mildew"
    elif pct["orange"] > 8:
        disease = "rust"
    elif pct["black"] > 6 and pct["brown"] > 10:
        disease = "late_blight"
    elif pct["brown"] > 12:
        disease = "early_blight"
    elif pct["yellow"] > 20 and pct["green"] < 55:
        disease = "nutrient_deficiency"
    elif pct["green"] > 80:
        disease = "healthy"
    elif pct["brown"] > 5 or pct["yellow"] > 10:
        disease = "early_blight"
    else:
        disease = "healthy"

    if disease == "healthy":
        affected = max(0.0, 100 - pct["green"] - pct["other"])
    else:
        affected = pct["brown"] + pct["yellow"] + pct["white"] + pct["black"] + pct["orange"]

    signature_strength = pct["green"] if disease == "healthy" else max(
        pct["brown"], pct["yellow"], pct["white"], pct["orange"], pct["black"]
    )
    confidence = min(94, 55 + signature_strength * 0.9)

    if affected > 35:
        severity = "severe"
    elif affected > 15:
        severity = "moderate"
    else:
        severity = "mild"

    return {
        "disease_code": disease,
        "confidence": round(confidence, 1),
        "severity": severity,
        "affected_pct": round(affected, 1),
        "pct": {k: round(v, 1) for k, v in pct.items()},
    }


# --------------------------------------------------------------- API routes --
@app.route("/api/scan", methods=["POST"])
def create_scan():
    """Accepts an uploaded leaf image, runs analysis, saves the image to disk,
    and writes a permanent row into the scans table."""
    if "image" not in request.files:
        return jsonify({"error": "no image file provided"}), 400

    file = request.files["image"]
    village = request.form.get("village", "")
    district = request.form.get("district", "")
    farmer_id = request.form.get("farmer_id") or None
    latitude = request.form.get("latitude")
    longitude = request.form.get("longitude")

    pil_img = Image.open(file.stream)
    result = analyze_leaf_image(pil_img)

    # Save the original image to disk under uploads/YYYY/MM/
    now = datetime.now()
    rel_dir = os.path.join("uploads", f"{now.year:04d}", f"{now.month:02d}")
    abs_dir = os.path.join(BASE_DIR, rel_dir)
    os.makedirs(abs_dir, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.jpg"
    rel_path = os.path.join(rel_dir, filename)
    pil_img.convert("RGB").save(os.path.join(abs_dir, filename), "JPEG", quality=85)

    db = get_db()
    disease_row = db.execute(
        "SELECT id FROM diseases WHERE code = ?", (result["disease_code"],)
    ).fetchone()
    if disease_row is None:
        return jsonify({"error": f"unknown disease code {result['disease_code']}"}), 500

    cur = db.execute(
        """INSERT INTO scans
           (farmer_id, disease_id, image_path, confidence, severity, affected_pct,
            green_pct, brown_pct, yellow_pct, white_pct, black_pct, orange_pct,
            village, district, latitude, longitude)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            farmer_id, disease_row["id"], rel_path.replace("\\", "/"),
            result["confidence"], result["severity"], result["affected_pct"],
            result["pct"]["green"], result["pct"]["brown"], result["pct"]["yellow"],
            result["pct"]["white"], result["pct"]["black"], result["pct"]["orange"],
            village, district,
            float(latitude) if latitude else None,
            float(longitude) if longitude else None,
        ),
    )
    db.commit()
    scan_id = cur.lastrowid

    disease = db.execute("SELECT * FROM diseases WHERE id = ?", (disease_row["id"],)).fetchone()

    return jsonify({
        "scan_id": scan_id,
        "image_path": rel_path.replace("\\", "/"),
        "confidence": result["confidence"],
        "severity": result["severity"],
        "affected_pct": result["affected_pct"],
        "pct": result["pct"],
        "disease": {
            "code": disease["code"],
            "name": json.loads(disease["name_json"]),
            "crop": json.loads(disease["crop_json"]),
            "organic": json.loads(disease["organic_json"]),
            "chemical": json.loads(disease["chemical_json"]),
            "precaution": json.loads(disease["precaution_json"]),
        },
    })


@app.route("/api/scans", methods=["GET"])
def list_scans():
    """Real SQL read of scan history, most recent first, with optional filters."""
    db = get_db()
    village = request.args.get("village")
    disease_code = request.args.get("disease")
    limit = min(int(request.args.get("limit", 50)), 200)

    query = """SELECT s.*, d.code AS disease_code, d.name_json
               FROM scans s JOIN diseases d ON d.id = s.disease_id WHERE 1=1"""
    params = []
    if village:
        query += " AND s.village = ?"
        params.append(village)
    if disease_code:
        query += " AND d.code = ?"
        params.append(disease_code)
    query += " ORDER BY s.created_at DESC LIMIT ?"
    params.append(limit)

    rows = db.execute(query, params).fetchall()
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "image_path": r["image_path"], "confidence": r["confidence"],
            "severity": r["severity"], "affected_pct": r["affected_pct"],
            "village": r["village"], "district": r["district"], "created_at": r["created_at"],
            "disease_code": r["disease_code"], "disease_name": json.loads(r["name_json"]),
        })
    return jsonify(out)


@app.route("/api/stats", methods=["GET"])
def stats():
    """Aggregate SQL query — disease frequency across all recorded scans.
    This is the real basis for the 'outbreak mapping' feature mentioned in the report."""
    db = get_db()
    rows = db.execute(
        """SELECT d.code, d.name_json, COUNT(*) as cnt
           FROM scans s JOIN diseases d ON d.id = s.disease_id
           GROUP BY d.code ORDER BY cnt DESC"""
    ).fetchall()
    total = db.execute("SELECT COUNT(*) as c FROM scans").fetchone()["c"]
    return jsonify({
        "total_scans": total,
        "by_disease": [
            {"code": r["code"], "name": json.loads(r["name_json"]), "count": r["cnt"]}
            for r in rows
        ],
    })


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    data = request.get_json(force=True)
    db = get_db()
    db.execute(
        "INSERT INTO feedback (scan_id, was_correct, actual_disease, notes) VALUES (?,?,?,?)",
        (data.get("scan_id"), data.get("was_correct"), data.get("actual_disease"), data.get("notes")),
    )
    db.commit()
    return jsonify({"status": "recorded"})


@app.route("/uploads/<path:filepath>")
def serve_upload(filepath):
    return send_from_directory(UPLOAD_DIR, filepath)


@app.route("/")
def index():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    ensure_db_ready()
    print(f"Database ready at {DB_PATH}")
    print(f"Uploaded images will be stored under {UPLOAD_DIR}/YYYY/MM/")
    app.run(debug=True, port=5000)
