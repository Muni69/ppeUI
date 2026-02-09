import sqlite3
import numpy as np
import face_recognition
import os
import json
from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "nigganand_swami"
UPLOAD_FOLDER = 'static/faces'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DB_NAME = "safety_system.db"


# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # 1. Logs Table
    c.execute('''CREATE TABLE IF NOT EXISTS logs
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, name TEXT, status TEXT, details TEXT)''')
    # 2. Config Table (Stores required PPE IDs as a JSON list)
    c.execute('''CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT)''')
    # 3. Users Table (Stores Name and Face Encoding)
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, encoding TEXT, image_path TEXT)''')

    # Set default PPE (Vest=16, Helmet=10) if not exists
    c.execute("INSERT OR IGNORE INTO config (key, value) VALUES ('required_ppe', '[10, 16]')")
    conn.commit()
    conn.close()


init_db()


# --- WEB ROUTES (For Admin) ---
@app.route('/')
def dashboard():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    # Get Logs
    logs = conn.execute("SELECT * FROM logs ORDER BY id DESC LIMIT 50").fetchall()
    # Get Current PPE Rules
    config = conn.execute("SELECT value FROM config WHERE key='required_ppe'").fetchone()
    current_ppe = json.loads(config['value']) if config else []
    conn.close()

    return render_template('dashboard.html', logs=logs, current_ppe=current_ppe)


@app.route('/faces', methods=['GET', 'POST'])
def manage_faces():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    if request.method == 'POST':
        name = request.form['name']
        file = request.files['image']
        if file and name:
            filename = secure_filename(f"{name}_{file.filename}")
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)

            # Process Face Encoding
            image = face_recognition.load_image_file(path)
            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:
                # Convert numpy array to JSON string for storage
                encoding_json = json.dumps(encodings[0].tolist())
                conn.execute("INSERT INTO users (name, encoding, image_path) VALUES (?, ?, ?)",
                             (name, encoding_json, path))
                conn.commit()
            else:
                return "Error: No face found in photo!", 400

    users = conn.execute("SELECT * FROM users").fetchall()
    conn.close()
    return render_template('faces.html', users=users)


@app.route('/update_ppe', methods=['POST'])
def update_ppe():
    # Get selected checkbox IDs from form
    selected_ids = request.form.getlist('ppe_ids')  # ['10', '16', ...]
    # Convert to JSON string
    json_data = json.dumps([int(i) for i in selected_ids])

    conn = sqlite3.connect(DB_NAME)
    conn.execute("UPDATE config SET value = ? WHERE key='required_ppe'", (json_data,))
    conn.commit()
    conn.close()
    return redirect(url_for('dashboard'))


@app.route('/delete_user/<int:user_id>')
def delete_user(user_id):
    conn = sqlite3.connect(DB_NAME)
    conn.execute("DELETE FROM users WHERE id=?", (user_id,))
    conn.commit()
    conn.close()
    return redirect(url_for('manage_faces'))


# --- API ROUTES (For Gate App) ---
@app.route('/api/sync', methods=['GET'])
def api_sync():
    """ Sends PPE Rules and All Face Encodings to the Gate """
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    # Get Rules
    config = conn.execute("SELECT value FROM config WHERE key='required_ppe'").fetchone()
    required_ids = json.loads(config['value'])

    # Get Faces
    users = conn.execute("SELECT name, encoding FROM users").fetchall()
    faces_data = []
    for u in users:
        faces_data.append({
            "name": u['name'],
            "encoding": json.loads(u['encoding'])  # Convert string back to list
        })

    conn.close()
    return jsonify({"required_ppe": required_ids, "faces": faces_data})


@app.route('/api/log', methods=['POST'])
def api_log():
    data = request.json
    conn = sqlite3.connect(DB_NAME)
    conn.execute("INSERT INTO logs (timestamp, name, status, details) VALUES (datetime('now'), ?, ?, ?)",
                 (data.get('name'), data.get('status'), data.get('details')))
    conn.commit()
    conn.close()
    return "OK", 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)