import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request
from collections import deque, Counter
from datetime import datetime
import threading
import atexit
import time
import sqlite3
from pathlib import Path

# ============================================================
# AI BASED SMART CLASSROOM ATTENDANCE SYSTEM
# Website + Teacher Dashboard
# Malnad College of Engineering, Hassan
# ============================================================

DETECTOR_MODEL = "models/face_detection_yunet_2026may.onnx"
RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"
EMBEDDING_DATABASE = "embeddings/student_embeddings.npz"

# Conservative open-set recognition settings. Tune these with both registered
# students and people who are NOT in the dataset before using real attendance.
THRESHOLD = 0.420             # Minimum aggregated student similarity
MIN_SCORE_MARGIN = 0.060      # Best student must beat second-best by this amount
TOP_REFERENCES = 3            # Aggregate up to the top 3 references per student
HISTORY_SIZE = 7
MIN_VOTES = 5

app = Flask(__name__)

camera = None
attendance_running = False
# Tracks whether the active session was started manually or by the timetable.
# The scheduler must never stop a teacher-started manual session.
attendance_source = None
attendance_records = {}
manual_absent_students = set()
recognition_history = deque(maxlen=HISTORY_SIZE)

last_name = "UNKNOWN"
last_similarity = 0.0
last_vote_text = "0/7"
session_started_at = None
session_id = None

camera_lock = threading.Lock()

# ============================================================
# SQLITE ATTENDANCE DATABASE
# ============================================================

DATABASE_PATH = Path("database/attendance.db")
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

def get_db():
    conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            student_name TEXT NOT NULL,
            marked_at TEXT NOT NULL,
            similarity REAL NOT NULL,
            UNIQUE(session_id, student_name),
            FOREIGN KEY(session_id) REFERENCES attendance_sessions(id)
        )
    """)
    # Backward-compatible migration for existing databases.
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(attendance)").fetchall()}
    if "method" not in columns:
        conn.execute("ALTER TABLE attendance ADD COLUMN method TEXT NOT NULL DEFAULT 'AI'")
    conn.commit()
    conn.close()

init_database()

# ============================================================
# LOAD DATABASE
# ============================================================

print("=" * 70)
print("AI BASED SMART CLASSROOM ATTENDANCE SYSTEM")
print("Malnad College of Engineering, Hassan")
print("=" * 70)

data = np.load(EMBEDDING_DATABASE, allow_pickle=True)
stored_embeddings = data["embeddings"]
stored_labels = data["labels"]

unique_students = sorted(set(str(x) for x in stored_labels))

print(f"Embeddings : {stored_embeddings.shape}")
print(f"Students   : {len(unique_students)}")

# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading YuNet...")
detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL, "", (320, 320), 0.6, 0.3, 5000
)
print("YuNet loaded.")

print("Loading SFace...")
recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL, ""
)
print("SFace loaded.")


# ============================================================
# CAMERA
# ============================================================

def start_camera():
    global camera

    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            camera = None
            return False

    return True


def stop_camera():
    global camera

    if camera is not None:
        camera.release()
        camera = None


# ============================================================
# RECOGNITION RESET
# ============================================================

def reset_recognition():
    global last_name, last_similarity, last_vote_text

    recognition_history.clear()
    last_name = "UNKNOWN"
    last_similarity = 0.0
    last_vote_text = f"0/{HISTORY_SIZE}"


# ============================================================
# ATTENDANCE
# ============================================================

def mark_attendance(student_name, similarity, method="AI"):
    global attendance_records, session_id

    if session_id is None or student_name in attendance_records:
        return False

    now = datetime.now()
    marked_at = now.strftime("%Y-%m-%d %H:%M:%S")
    similarity_value = round(float(similarity), 3)

    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO attendance (session_id, student_name, marked_at, similarity, method) VALUES (?, ?, ?, ?, ?)",
            (session_id, student_name, marked_at, similarity_value, method)
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return False
    conn.close()

    attendance_records[student_name] = {
        "status": "PRESENT",
        "time": now.strftime("%H:%M:%S"),
        "similarity": similarity_value,
        "method": method,
    }

    print(
        f"ATTENDANCE MARKED | {student_name} | "
        f"Similarity: {similarity:.3f} | Method: {method} | "
        f"Time: {now.strftime('%H:%M:%S')} | DB saved"
    )

    return True


# ============================================================
# FRAME PROCESSING
# ============================================================

def get_student_scores(live_feature):
    """Return one score per student, aggregating several references.

    The old code chose the single closest image from the entire dataset. That
    can falsely label an unregistered person if one photo happens to look
    similar. Here we score each student separately using the average of that
    student's strongest references, then compare the best two students.
    """
    scores = {}

    for student in unique_students:
        student_features = stored_embeddings[
            np.asarray([str(label) == student for label in stored_labels])
        ]
        if len(student_features) == 0:
            continue

        similarities = []
        for stored_feature in student_features:
            score = recognizer.match(
                live_feature,
                stored_feature,
                cv2.FaceRecognizerSF_FR_COSINE
            )
            similarities.append(float(score))

        similarities.sort(reverse=True)
        top_scores = similarities[:min(TOP_REFERENCES, len(similarities))]
        scores[student] = float(np.mean(top_scores))

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def draw_unknown(frame, x, y, w, h, score, reason="NOT CONFIDENT"):
    """Display an unaccepted match and ensure it cannot mark attendance."""
    global last_name, last_similarity, last_vote_text

    reset_recognition()
    last_name = "UNKNOWN"
    last_similarity = float(score)
    last_vote_text = f"0/{HISTORY_SIZE}"

    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(
        frame, f"UNKNOWN {score:.3f} - {reason}",
        (x, max(y - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX,
        0.52, (0, 0, 255), 2
    )
    return frame


def process_frame(frame):
    global last_name, last_similarity, last_vote_text

    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)

    if faces is None or len(faces) == 0:
        reset_recognition()
        cv2.putText(
            frame, "NO FACE DETECTED", (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )
        return frame

    # Keep the existing behaviour: process the largest detected face.
    face = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = face[:4].astype(int)

    aligned_face = recognizer.alignCrop(frame, face)
    live_feature = recognizer.feature(aligned_face)
    ranked_scores = get_student_scores(live_feature)

    if not ranked_scores:
        return draw_unknown(frame, x, y, w, h, 0.0, "NO REFERENCES")

    candidate_name, best_similarity = ranked_scores[0]
    second_similarity = ranked_scores[1][1] if len(ranked_scores) > 1 else -1.0
    score_margin = best_similarity - second_similarity
    last_similarity = best_similarity

    # Reject weak matches AND ambiguous matches. A closest match alone is not
    # enough evidence that the person belongs to the registered student list.
    if best_similarity < THRESHOLD:
        return draw_unknown(frame, x, y, w, h, best_similarity, "LOW SCORE")

    if len(ranked_scores) > 1 and score_margin < MIN_SCORE_MARGIN:
        return draw_unknown(frame, x, y, w, h, best_similarity, "AMBIGUOUS")

    recognition_history.append(candidate_name)
    counts = Counter(recognition_history)
    most_common_name, vote_count = counts.most_common(1)[0]
    last_vote_text = f"{vote_count}/{HISTORY_SIZE}"

    if vote_count >= MIN_VOTES:
        stable_name = most_common_name
        last_name = stable_name
        box_color = (0, 210, 80)
        if stable_name not in attendance_records and stable_name not in manual_absent_students:
            mark_attendance(stable_name, best_similarity)
    else:
        stable_name = "CHECKING"
        last_name = "CHECKING"
        box_color = (0, 210, 255)

    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
    display_text = (
        f"{stable_name} {best_similarity:.3f}"
        if stable_name != "CHECKING"
        else f"Checking... {candidate_name} {best_similarity:.3f}"
    )
    cv2.putText(
        frame, display_text, (x, max(y - 10, 30)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, box_color, 2
    )
    cv2.putText(
        frame, f"Stable: {vote_count}/{HISTORY_SIZE} | Margin: {score_margin:.3f}",
        (x, y + h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
        (255, 255, 255), 2
    )

    if stable_name in attendance_records:
        cv2.putText(
            frame, "PRESENT", (x, y + h + 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2
        )

    return frame


# ============================================================
# VIDEO STREAM
# ============================================================

def generate_frames():
    global camera

    while attendance_running:
        if camera is None:
            break

        with camera_lock:
            success, frame = camera.read()

        if not success:
            break

        frame = process_frame(frame)

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


# ============================================================
# FRONT PAGE
# ============================================================

HOME_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MCE | Smart Classroom Attendance</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:#172033;background:#f6f8fb}.nav{height:76px;display:flex;align-items:center;justify-content:space-between;padding:0 6%;background:#fff;border-bottom:1px solid #e8edf3;position:sticky;top:0;z-index:50}.brand{display:flex;align-items:center;gap:13px}.crest{width:46px;height:46px;border-radius:12px;background:linear-gradient(145deg,#092d50,#1478a7);color:#fff;display:grid;place-items:center;font-weight:900;letter-spacing:.5px;box-shadow:0 8px 20px rgba(9,45,80,.2)}.brand strong{display:block;color:#092d50;font-size:15px}.brand small{display:block;color:#718096;margin-top:2px}.navlinks{display:flex;align-items:center;gap:24px}.navlinks a{text-decoration:none;color:#425466;font-weight:700;font-size:14px}.navdash{padding:11px 17px;border-radius:10px;background:#0b4f78;color:#fff!important}.hero{position:relative;overflow:hidden;padding:92px 7% 105px;background:linear-gradient(120deg,#062b4b 0%,#0a527c 55%,#1593b5 100%);color:#fff}.hero:before{content:"";position:absolute;width:520px;height:520px;border-radius:50%;right:-150px;top:-220px;background:rgba(255,255,255,.08)}.hero:after{content:"";position:absolute;width:360px;height:360px;border-radius:50%;right:18%;bottom:-260px;background:rgba(141,227,255,.12)}.hero-grid{position:relative;z-index:1;max-width:1200px;margin:auto;display:grid;grid-template-columns:1.25fr .75fr;gap:55px;align-items:center}.eyebrow{display:inline-flex;gap:8px;align-items:center;padding:8px 13px;border:1px solid rgba(255,255,255,.28);background:rgba(255,255,255,.08);border-radius:30px;font-size:12px;font-weight:800;letter-spacing:.7px}.hero h1{font-size:clamp(40px,5.2vw,70px);line-height:1.02;margin:20px 0 18px;letter-spacing:-2px}.hero h1 span{color:#8de7ff}.hero p{max-width:720px;color:#e5f5fb;font-size:18px;line-height:1.75;margin:0}.buttons{display:flex;gap:12px;flex-wrap:wrap;margin-top:30px}.btn{display:inline-block;text-decoration:none;font-weight:800;padding:14px 20px;border-radius:11px}.primary{background:#fff;color:#0a4b70}.secondary{border:1px solid rgba(255,255,255,.35);background:rgba(255,255,255,.08);color:#fff}.hero-panel{background:rgba(255,255,255,.11);border:1px solid rgba(255,255,255,.2);border-radius:24px;padding:28px;backdrop-filter:blur(12px);box-shadow:0 25px 70px rgba(0,0,0,.18)}.hero-panel .mini{color:#bfefff;font-size:12px;font-weight:800;letter-spacing:1px}.hero-panel h2{margin:8px 0 6px;font-size:25px}.hero-panel p{font-size:14px;line-height:1.6;color:#e4f4f9}.fact{display:flex;justify-content:space-between;gap:15px;padding:15px 0;border-top:1px solid rgba(255,255,255,.16);font-size:14px}.fact strong{text-align:right}.section{padding:78px 7%}.container{max-width:1200px;margin:auto}.section-head{text-align:center;max-width:780px;margin:0 auto 45px}.section-head .tag{color:#0d7096;font-weight:800;font-size:12px;letter-spacing:1px}.section-head h2{font-size:36px;margin:9px 0 12px;color:#102b45}.section-head p{color:#68788a;line-height:1.7;margin:0}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}.card{background:#fff;border:1px solid #e5eaf0;border-radius:18px;padding:28px;box-shadow:0 10px 32px rgba(17,48,76,.06)}.icon{width:52px;height:52px;border-radius:14px;background:#e9f6fa;color:#0b698e;display:grid;place-items:center;font-size:23px;margin-bottom:18px}.card h3{margin:0 0 10px;color:#17324c}.card p{margin:0;color:#68788a;line-height:1.65}.about{background:#eef5f8}.college{display:grid;grid-template-columns:1fr 1fr;gap:30px;align-items:stretch}.college-box{background:#fff;border-radius:20px;border:1px solid #e1e9ef;padding:32px;box-shadow:0 10px 30px rgba(17,48,76,.05)}.college-box h3{margin-top:0;color:#0b4f78;font-size:24px}.college-box p{color:#68788a;line-height:1.75}.facts-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:22px}.factbox{padding:17px;border-radius:13px;background:#f4f8fa}.factbox b{display:block;color:#17324c;margin-bottom:4px}.factbox span{color:#6c7b8a;font-size:13px}.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}.step{position:relative;background:#fff;border:1px solid #e4e9ef;border-radius:17px;padding:25px}.stepno{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;background:#0b5d84;color:#fff;font-weight:900;margin-bottom:16px}.step h3{margin:0 0 8px;font-size:17px}.step p{margin:0;color:#68788a;line-height:1.55;font-size:14px}.cta{padding:78px 7%;background:linear-gradient(120deg,#092d4e,#0c628b);color:#fff;text-align:center}.cta h2{font-size:38px;margin:0 0 12px}.cta p{max-width:700px;margin:0 auto;color:#d9edf5;line-height:1.7}.cta .buttons{justify-content:center}.footer{padding:30px 7%;background:#061f35;color:#bcd0dd}.footer-inner{max-width:1200px;margin:auto;display:flex;justify-content:space-between;gap:20px;align-items:center}.footer small{color:#8fa8b8}.footer a{color:#dff6ff;text-decoration:none;font-weight:700}@media(max-width:900px){.hero-grid,.college{grid-template-columns:1fr}.cards{grid-template-columns:1fr}.steps{grid-template-columns:1fr 1fr}.navlinks a:not(.navdash){display:none}}@media(max-width:560px){.hero{padding:65px 5% 75px}.section{padding:60px 5%}.steps,.facts-grid{grid-template-columns:1fr}.footer-inner{flex-direction:column;text-align:center}.hero h1{letter-spacing:-1px}.brand small{display:none}}

.timetable-panel { margin: 0 0 18px; }
.timetable-note { padding: 14px 20px; background: #eef7ff; color: #24506e; border-bottom: 1px solid #dcecf7; font-size: 14px; }
.timetable-wrap { overflow-x: auto; }
.timetable-table { min-width: 850px; }
.timetable-table td:first-child { font-weight: 800; color: #0b4670; white-space: nowrap; }
.timetable-table td { vertical-align: top; }
.timetable-table .break-cell { color: #8a6b28; background: #fffaf0; }

</style>
</head>
<body>
<nav class="nav">
  <div class="brand"><div class="crest">MCE</div><div><strong>Malnad College of Engineering</strong><small>Hassan • Karnataka</small></div></div>
  <div class="navlinks"><a href="#college">College</a><a href="#project">Project</a><a href="#how">How It Works</a><a class="navdash" href="/dashboard">Teacher Dashboard →</a></div>
</nav>

<section class="hero">
 <div class="hero-grid">
  <div>
   <span class="eyebrow">CSE (AI&amp;ML) • MINI PROJECT • COMPUTER VISION</span>
   <h1>Smart Classroom<br><span>Attendance System</span></h1>
   <p>An AI-based classroom attendance system developed for Malnad College of Engineering, Hassan. It combines face detection, face recognition and stable frame-based verification to help teachers record attendance with less manual work.</p>
   <div class="buttons"><a class="btn primary" href="/dashboard">Open Teacher Dashboard</a><a class="btn secondary" href="https://www.mcehassan.ac.in/" target="_blank">Visit Official MCE Website ↗</a></div>
  </div>
  <div class="hero-panel">
   <div class="mini">INSTITUTION</div><h2>Malnad College of Engineering</h2><p>An autonomous institution affiliated to Visvesvaraya Technological University (VTU), with a long-standing engineering education and research legacy.</p>
   <div class="fact"><span>Established</span><strong>1960</strong></div>
   <div class="fact"><span>Location</span><strong>Hassan, Karnataka</strong></div>
   <div class="fact"><span>Project</span><strong>AI Smart Attendance</strong></div>
   <div class="fact"><span>Students in database</span><strong>13</strong></div>
  </div>
 </div>
</section>

<section class="section" id="college">
 <div class="container">
  <div class="section-head"><div class="tag">ABOUT MCE</div><h2>Built around engineering education and innovation</h2><p>Malnad College of Engineering was established in 1960 as a joint venture of the Government of India, Government of Karnataka and the Malnad Technical Education Society, Hassan.</p></div>
  <div class="college">
   <div class="college-box"><h3>Why this project belongs here</h3><p>This project applies computer vision and artificial intelligence to a real classroom workflow. The goal is not simply to recognize faces, but to turn recognition into a controlled attendance process that a teacher can start, stop and monitor.</p><div class="facts-grid"><div class="factbox"><b>Department</b><span>CSE (Artificial Intelligence &amp; Machine Learning)</span></div><div class="factbox"><b>System Type</b><span>Web-based classroom attendance</span></div><div class="factbox"><b>Detection</b><span>OpenCV YuNet</span></div><div class="factbox"><b>Recognition</b><span>OpenCV SFace</span></div></div></div>
   <div class="college-box"><h3>Project objective</h3><p>Reduce repeated manual roll calls while keeping the teacher in control of the attendance session. The current implementation uses stable recognition: a student must receive at least 5 matching votes in the latest 7 frames before attendance is accepted.</p><div class="facts-grid"><div class="factbox"><b>Duplicate protection</b><span>One attendance entry per student per session</span></div><div class="factbox"><b>Live feedback</b><span>Similarity and stable-vote information</span></div><div class="factbox"><b>Teacher control</b><span>Start, stop and reset session</span></div><div class="factbox"><b>Current dataset</b><span>99 embeddings across 13 students</span></div></div></div>
  </div>
 </div>
</section>

<section class="section about" id="project">
 <div class="container"><div class="section-head"><div class="tag">SYSTEM MODULES</div><h2>From camera input to attendance</h2><p>The system is divided into clear modules so each part has a specific responsibility.</p></div>
  <div class="cards">
   <div class="card"><div class="icon">◎</div><h3>Face Detection</h3><p>YuNet locates faces in the live camera frame and provides the face region and landmarks needed for alignment.</p></div>
   <div class="card"><div class="icon">◉</div><h3>Face Recognition</h3><p>SFace converts an aligned face into a feature representation and compares it with the registered student embeddings.</p></div>
   <div class="card"><div class="icon">✓</div><h3>Attendance Logic</h3><p>Stable recognition is required before marking a student present, and duplicate attendance is blocked during the same session.</p></div>
  </div>
 </div>
</section>

<section class="section" id="how">
 <div class="container"><div class="section-head"><div class="tag">HOW IT WORKS</div><h2>Four simple stages</h2><p>The teacher only needs to start the attendance session; the system handles the recognition workflow.</p></div>
  <div class="steps">
   <div class="step"><div class="stepno">1</div><h3>Start Session</h3><p>The teacher opens the dashboard and starts the classroom attendance session.</p></div>
   <div class="step"><div class="stepno">2</div><h3>Detect Face</h3><p>The camera feed is processed and YuNet detects the visible face.</p></div>
   <div class="step"><div class="stepno">3</div><h3>Verify Identity</h3><p>SFace compares the live face with the registered embedding database.</p></div>
   <div class="step"><div class="stepno">4</div><h3>Mark Attendance</h3><p>After stable recognition, the student is marked present once for the session.</p></div>
  </div>
 </div>
</section>

<section class="cta">
 <h2>Ready to take attendance?</h2><p>Open the teacher dashboard to start a live classroom attendance session and monitor recognition in real time.</p><div class="buttons"><a class="btn primary" href="/dashboard">Open Teacher Dashboard →</a></div>
</section>

<footer class="footer"><div class="footer-inner"><div><strong>AI Based Smart Classroom Attendance System</strong><br><small>Malnad College of Engineering • CSE (AI&amp;ML) • Hassan</small></div><a href="https://www.mcehassan.ac.in/" target="_blank">Official MCE Website ↗</a></div></footer>
</body>
</html>
"""


# ============================================================
# TEACHER DASHBOARD
# ============================================================

DASHBOARD_HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Teacher Dashboard | MCE Smart Attendance</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: Inter, Arial, sans-serif;
    background: #f4f7fb;
    color: #172033;
}

.topbar {
    background: #092e52;
    color: white;
    min-height: 70px;
    padding: 0 4%;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-weight: 800;
}

.logo {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: #1684b8;
    display: grid;
    place-items: center;
    font-size: 12px;
}

.navlinks {
    display: flex;
    gap: 18px;
    align-items: center;
}

.navlinks a {
    color: white;
    text-decoration: none;
    opacity: .9;
}

.wrapper {
    width: 94%;
    max-width: 1450px;
    margin: 25px auto 50px;
}

.title-row {
    display: flex;
    justify-content: space-between;
    align-items: end;
    gap: 20px;
    margin-bottom: 22px;
}

.title-row h1 {
    margin: 0 0 5px;
    font-size: 32px;
}

.muted {
    color: #6b778c;
}

.controls {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

button {
    border: 0;
    padding: 12px 18px;
    border-radius: 9px;
    color: white;
    font-weight: 800;
    cursor: pointer;
}

.start { background: #138a50; }
.stop { background: #d43c3c; }
.reset { background: #e1a000; }

.cards {
    display: grid;
    grid-template-columns: repeat(4,1fr);
    gap: 15px;
    margin-bottom: 18px;
}

.stat-card {
    background: white;
    border: 1px solid #e6eaf0;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(20,45,75,.05);
}

.stat-label {
    color: #6b778c;
    font-size: 13px;
    font-weight: 700;
}

.stat-number {
    font-size: 28px;
    font-weight: 900;
    margin-top: 8px;
    color: #0b4670;
}

.main-grid {
    display: grid;
    grid-template-columns: 1.55fr .9fr;
    gap: 18px;
}

.panel {
    background: white;
    border: 1px solid #e6eaf0;
    border-radius: 15px;
    box-shadow: 0 5px 18px rgba(20,45,75,.05);
    overflow: hidden;
}

.panel-head {
    padding: 17px 20px;
    border-bottom: 1px solid #e9edf2;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.panel-head h2 {
    margin: 0;
    font-size: 18px;
}

.camera-wrap {
    background: #06131f;
    padding: 12px;
    min-height: 500px;
    display: grid;
    place-items: center;
}

.camera-wrap img {
    width: 100%;
    max-height: 600px;
    object-fit: contain;
    border-radius: 9px;
}

.camera-off {
    color: #9db0c1;
    text-align: center;
    padding: 100px 20px;
}

.live-box {
    padding: 18px;
}

.live-name {
    font-size: 25px;
    font-weight: 900;
    color: #0a4c76;
}

.live-score {
    margin-top: 6px;
    color: #5d6b7d;
}

.stable {
    display: inline-block;
    margin-top: 12px;
    padding: 8px 11px;
    border-radius: 20px;
    background: #e8f7ef;
    color: #137c48;
    font-weight: 800;
}

.info-list {
    margin-top: 18px;
    border-top: 1px solid #edf0f4;
}

.info-row {
    display: flex;
    justify-content: space-between;
    gap: 20px;
    padding: 12px 0;
    border-bottom: 1px solid #edf0f4;
}

.info-row span:first-child {
    color: #6b778c;
}

.attendance-panel {
    margin-top: 18px;
}

.table-wrap {
    overflow-x: auto;
}

table {
    width: 100%;
    border-collapse: collapse;
}

th {
    background: #103e67;
    color: white;
    padding: 13px 12px;
    text-align: left;
    font-size: 13px;
}

td {
    padding: 12px;
    border-bottom: 1px solid #edf0f4;
    font-size: 14px;
}

.present {
    color: #11844d;
    font-weight: 900;
}

.absent {
    color: #c73b3b;
    font-weight: 800;
}
.manual-btn { border:0; border-radius:7px; padding:8px 10px; font-weight:800; cursor:pointer; color:#fff; background:#0b5d84; }
.manual-btn.remove { background:#bd3434; }
.manual-btn:disabled { opacity:.45; cursor:not-allowed; }

.badge-running {
    color: #11844d;
    background: #e8f7ef;
    padding: 7px 10px;
    border-radius: 20px;
    font-weight: 800;
}

.badge-stopped {
    color: #a15f00;
    background: #fff4d8;
    padding: 7px 10px;
    border-radius: 20px;
    font-weight: 800;
}

.footer {
    margin-top: 25px;
    text-align: center;
    color: #7b8797;
    font-size: 13px;
}

@media(max-width:1000px) {
    .cards { grid-template-columns: repeat(2,1fr); }
    .main-grid { grid-template-columns: 1fr; }
}

@media(max-width:650px) {
    .cards { grid-template-columns: 1fr; }
    .title-row { align-items: start; flex-direction: column; }
    .topbar { padding: 12px 4%; }
}
</style>
</head>

<body>

<header class="topbar">
    <div class="brand">
        <div class="logo">MCE</div>
        <div>MCE Smart Attendance</div>
    </div>

    <div class="navlinks">
        <a href="/">Home</a>
        <a href="/history">Attendance History</a>
        <span>Teacher Dashboard</span>
    </div>
</header>

<main class="wrapper">

    <div class="title-row">
        <div>
            <h1>Teacher Dashboard</h1>
            <div class="muted">
                AI Based Smart Classroom Attendance System
            </div>
        </div>

        <div class="controls">
            <button class="start" onclick="startAttendance()">
                START ATTENDANCE
            </button>

            <button class="stop" onclick="stopAttendance()">
                STOP
            </button>

            <button class="reset" onclick="resetSession()">
                RESET SESSION
            </button>
        </div>
    </div>


    <section class="panel timetable-panel" aria-label="Class timetable">
        <div class="panel-head">
            <h2>Class Timetable — Monday to Saturday</h2>
            <span class="badge-running">Automatic schedule</span>
        </div>
        <div class="timetable-note">
            The scheduler follows these local Mac times and starts/stops attendance during listed class periods. Keep this app running and the Mac awake. Breaks and empty periods are not scheduled.
        </div>
        <div class="timetable-wrap">
            <table class="timetable-table">
                <thead><tr><th>Day</th><th>9:30–10:30</th><th>10:30–11:00</th><th>11:00–12:00</th><th>12:00–1:00</th><th>1:00–2:00</th><th>2:00–3:00</th><th>3:00–4:00</th><th>4:00–5:00</th><th>After 5:00</th></tr></thead>
                <tbody>
                    <tr><td>Monday</td><td>24AI508</td><td class="break-cell">Break</td><td>24AI503</td><td>24AI502</td><td class="break-cell">Lunch</td><td>24AI505A</td><td colspan="2">24EVS (3:00–5:00)</td><td>—</td></tr>
                    <tr><td>Tuesday</td><td>24AI501</td><td class="break-cell">Break</td><td colspan="2">24AI504 (11:00–1:00)</td><td class="break-cell">Lunch</td><td colspan="2">24AI506 (2:00–4:00)</td><td>—</td><td>—</td></tr>
                    <tr><td>Wednesday</td><td>24AI505A</td><td class="break-cell">Break</td><td>24AI504</td><td>24AI502</td><td class="break-cell">Lunch</td><td colspan="2">24AI506 (2:00–4:00)</td><td>—</td><td>—</td></tr>
                    <tr><td>Thursday</td><td>—</td><td class="break-cell">Break</td><td>24AI501</td><td>24AI504</td><td class="break-cell">Lunch</td><td colspan="2">24AI503 (2:00–4:00)</td><td>—</td><td>24NYP3 (4:30–6:30)</td></tr>
                    <tr><td>Friday</td><td>24AI508</td><td class="break-cell">Break</td><td>24AI502</td><td>24AI501</td><td class="break-cell">Lunch</td><td colspan="2">25AIL507 (2:00–4:00)</td><td>—</td><td>—</td></tr>
                    <tr><td>Saturday</td><td>24AI503</td><td class="break-cell">Break</td><td>24AI505A</td><td>24AI508</td><td class="break-cell">Lunch</td><td colspan="3">— (no scheduled class)</td><td>—</td></tr>
                </tbody>
            </table>
        </div>
        <div class="timetable-note">Subject codes: 24AI501 Software Engineering &amp; Project Management · 24AI502 Computer Networks · 24AI503 Theory of Computation · 24AI504 Deep Learning · 24AI505A Computer Graphics and Image Processing · 24AI506 Mini Project · 25AIL507 DevOps · 24AI508 Research Methodology and IPR · 24EVS Environmental Studies · 24NYP3 NSS, Yoga, PE.</div>
    </section>

    <section class="cards">
        <div class="stat-card">
            <div class="stat-label">TOTAL STUDENTS</div>
            <div class="stat-number" id="total">13</div>
        </div>

        <div class="stat-card">
            <div class="stat-label">PRESENT</div>
            <div class="stat-number" id="present">0</div>
        </div>

        <div class="stat-card">
            <div class="stat-label">ABSENT</div>
            <div class="stat-number" id="absent">13</div>
        </div>

        <div class="stat-card">
            <div class="stat-label">ATTENDANCE</div>
            <div class="stat-number" id="percentage">0%</div>
        </div>
    </section>

    <div class="main-grid">

        <section class="panel">
            <div class="panel-head">
                <h2>Live Camera & AI Recognition</h2>
                <span id="runBadge" class="badge-stopped">STOPPED</span>
            </div>

            <div class="camera-wrap">
                <img id="camera" style="display:none;" alt="Live camera">

                <div id="cameraOff" class="camera-off">
                    <h2>Camera is not running</h2>
                    <p>Click START ATTENDANCE to begin.</p>
                </div>
            </div>
        </section>

        <section class="panel">

            <div class="panel-head">
                <h2>Recognition Details</h2>
            </div>

            <div class="live-box">

                <div class="muted">CURRENT RESULT</div>

                <div class="live-name" id="liveName">
                    UNKNOWN
                </div>

                <div class="live-score">
                    Similarity:
                    <strong id="liveScore">0.000</strong>
                </div>

                <div class="stable" id="stableVotes">
                    Stable: 0/7
                </div>

                <div class="info-list">

                    <div class="info-row">
                        <span>Match limit</span>
                        <strong>0.420 + 0.060 margin</strong>
                    </div>

                    <div class="info-row">
                        <span>Stable requirement</span>
                        <strong>5 of 7 frames</strong>
                    </div>

                    <div class="info-row">
                        <span>Session</span>
                        <strong id="sessionTime">Not started</strong>
                    </div>

                    <div class="info-row">
                        <span>Last attendance</span>
                        <strong id="lastAttendance">-</strong>
                    </div>

                    <div class="info-row">
                        <span>Database</span>
                        <strong id="databaseStatus">SQLite</strong>
                    </div>

                    <div class="info-row">
                        <span>Saved records</span>
                        <strong id="savedRecords">0</strong>
                    </div>

                </div>

            </div>
        </section>

    </div>

    <section class="panel attendance-panel">

        <div class="panel-head">
            <h2>Attendance Records</h2>
            <span class="muted">AI marking + teacher manual correction</span>
        </div>

        <div class="table-wrap">

            <table>
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Student</th>
                        <th>Status</th>
                        <th>Time</th>
                        <th>Similarity / Method</th>
                        <th>Teacher Action</th>
                    </tr>
                </thead>

                <tbody id="attendanceTable"></tbody>

            </table>

        </div>

    </section>

    <div style="margin-top:18px;display:flex;justify-content:flex-end;">
        <a href="/history" style="text-decoration:none;background:#0b4f78;color:#fff;padding:12px 18px;border-radius:9px;font-weight:800;">
            View Attendance History →
        </a>
    </div>

    <div class="footer">
        Malnad College of Engineering, Hassan •
        Department of CSE (Artificial Intelligence & Machine Learning)
    </div>

</main>

<script>

let cameraRunning = false;
let dashboardSessionId = null;

function startAttendance() {
    fetch("/start")
    .then(r => r.json())
    .then(data => {
        if (data.success) {
            cameraRunning = true;

            const camera = document.getElementById("camera");
            camera.src = "/video_feed?" + Date.now();
            camera.style.display = "block";

            document.getElementById("cameraOff").style.display = "none";

            updateUI();
        } else {
            alert(data.message || "Could not start camera.");
        }
    });
}

function stopAttendance() {
    fetch("/stop")
    .then(r => r.json())
    .then(() => {
        cameraRunning = false;

        const camera = document.getElementById("camera");
        camera.src = "";
        camera.style.display = "none";

        document.getElementById("cameraOff").style.display = "block";

        updateUI();
    });
}

function resetSession() {
    if (!confirm("Reset the current attendance session?")) return;

    fetch("/reset")
    .then(r => r.json())
    .then(() => updateUI());
}

function manualAttendance(studentName, action) {
    const message = action === "mark"
        ? `Manually mark ${studentName} PRESENT in session #${dashboardSessionId || "new"}?`
        : `Remove ${studentName}'s attendance and mark ABSENT in session #${dashboardSessionId}?`;
    if (!confirm(message)) return;

    fetch("/manual-attendance", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({student_name: studentName, action: action, session_id: dashboardSessionId})
    })
    .then(async r => ({ok:r.ok, data:await r.json()}))
    .then(result => {
        if (!result.data.success) alert(result.data.message || "Could not update attendance.");
        else if (result.data.message) console.log(result.data.message);
        updateUI();
    })
    .catch(() => alert("Could not reach the attendance server."));
}

function updateUI() {
    fetch("/attendance")
    .then(r => r.json())
    .then(data => {
        dashboardSessionId = data.session_id;

        // If the timetable scheduler starts attendance in the background,
        // automatically attach the dashboard to the live camera stream.
        if (data.running && !cameraRunning) {
            cameraRunning = true;
            const camera = document.getElementById("camera");
            camera.src = "/video_feed?" + Date.now();
            camera.style.display = "block";
            document.getElementById("cameraOff").style.display = "none";
        } else if (!data.running && cameraRunning) {
            cameraRunning = false;
            const camera = document.getElementById("camera");
            camera.src = "";
            camera.style.display = "none";
            document.getElementById("cameraOff").style.display = "block";
        }

        document.getElementById("total").innerText =
            data.total;

        document.getElementById("present").innerText =
            data.present;

        document.getElementById("absent").innerText =
            data.absent;

        document.getElementById("percentage").innerText =
            data.percentage + "%";

        document.getElementById("liveName").innerText =
            data.last_name;

        document.getElementById("liveScore").innerText =
            data.last_similarity;

        document.getElementById("stableVotes").innerText =
            "Stable: " + data.last_votes;

        document.getElementById("sessionTime").innerText =
            data.session_time;

        document.getElementById("lastAttendance").innerText =
            data.last_attendance;

        document.getElementById("databaseStatus").innerText =
            data.database;

        document.getElementById("savedRecords").innerText =
            data.saved_records;

        const badge = document.getElementById("runBadge");

        if (data.running) {
            badge.innerText = "RUNNING";
            badge.className = "badge-running";
        } else {
            badge.innerText = "STOPPED";
            badge.className = "badge-stopped";
        }

        let html = "";

        data.students.forEach((student, index) => {

            const statusClass =
                student.status === "PRESENT"
                ? "present"
                : "absent";

            const actionLabel = student.status === "PRESENT" ? "Undo" : "Mark Present";
            const actionClass = student.status === "PRESENT" ? "manual-btn remove" : "manual-btn";
            html += `
                <tr>
                    <td>${index + 1}</td>
                    <td><strong>${student.name}</strong></td>
                    <td class="${statusClass}">${student.status}</td>
                    <td>${student.time}</td>
                    <td>${student.method === "MANUAL" ? "Manual" : student.similarity}</td>
                    <td><button class="${actionClass}" onclick='manualAttendance(${JSON.stringify(student.name)}, "${student.status === "PRESENT" ? "remove" : "mark"}")'>${actionLabel}</button></td>
                </tr>
            `;
        });

        document.getElementById("attendanceTable").innerHTML =
            html;
    });
}

setInterval(updateUI, 1000);
updateUI();

</script>

</body>
</html>
"""



# ============================================================
# ATTENDANCE HISTORY PAGE
# ============================================================

HISTORY_HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Attendance History | MCE Smart Attendance</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;background:#f4f7fb;color:#172033}
.topbar{background:#092e52;color:#fff;min-height:70px;padding:0 4%;display:flex;align-items:center;justify-content:space-between}
.brand{display:flex;align-items:center;gap:12px;font-weight:800}
.logo{width:40px;height:40px;border-radius:12px;background:#1684b8;display:grid;place-items:center;font-size:12px}
.navlinks{display:flex;gap:18px;align-items:center}
.navlinks a{color:#fff;text-decoration:none}
.wrapper{width:94%;max-width:1300px;margin:30px auto 60px}
.hero{background:linear-gradient(120deg,#092d4e,#0c628b);color:#fff;border-radius:18px;padding:30px;margin-bottom:20px}
.hero h1{margin:0 0 8px;font-size:32px}
.hero p{margin:0;color:#d8edf5;line-height:1.6}
.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-bottom:20px}
.card{background:#fff;border:1px solid #e4e9ef;border-radius:14px;padding:20px;box-shadow:0 5px 18px rgba(20,45,75,.05)}
.label{font-size:12px;color:#6b778c;font-weight:800}
.num{font-size:28px;font-weight:900;color:#0b4670;margin-top:7px}
.panel{background:#fff;border:1px solid #e4e9ef;border-radius:15px;overflow:hidden;box-shadow:0 5px 18px rgba(20,45,75,.05)}
.panel-head{padding:18px 20px;border-bottom:1px solid #e9edf2;display:flex;justify-content:space-between;align-items:center;gap:15px}
.panel-head h2{margin:0;font-size:19px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse}
th{background:#103e67;color:#fff;padding:13px;text-align:left;font-size:13px}
td{padding:13px;border-bottom:1px solid #edf0f4;font-size:14px}
.present{color:#11844d;font-weight:900}
.empty{padding:45px;text-align:center;color:#6b778c}
.action{display:inline-block;text-decoration:none;background:#0b5d84;color:#fff;padding:8px 12px;border-radius:8px;font-weight:800;font-size:12px}.delete-action{border:0;background:#bd3434;color:#fff;padding:8px 10px;border-radius:8px;font-weight:800;cursor:pointer;margin-left:5px}.danger{border:0;background:#bd3434;color:#fff;padding:11px 15px;border-radius:9px;font-weight:900;cursor:pointer}
.back{display:inline-block;margin-top:20px;text-decoration:none;color:#0b5d84;font-weight:800}
@media(max-width:850px){.summary{grid-template-columns:1fr 1fr}.navlinks a:not(:last-child){display:none}}
@media(max-width:520px){.summary{grid-template-columns:1fr}}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand"><div class="logo">MCE</div><div>MCE Smart Attendance</div></div>
  <div class="navlinks"><a href="/">Home</a><a href="/dashboard">Teacher Dashboard</a></div>
</header>

<main class="wrapper">
  <section class="hero">
    <h1>Attendance History</h1>
    <p>View previous classroom attendance sessions saved in the SQLite database.</p>
  </section>

  <section class="summary">
    <div class="card"><div class="label">TOTAL SESSIONS</div><div class="num" id="totalSessions">0</div></div>
    <div class="card"><div class="label">TOTAL RECORDS</div><div class="num" id="totalRecords">0</div></div>
    <div class="card"><div class="label">STUDENTS</div><div class="num" id="studentCount">13</div></div>
    <div class="card"><div class="label">DATABASE</div><div class="num" style="font-size:22px;">SQLite</div></div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>Previous Sessions</h2>
      <button class="danger" onclick="clearHistory()">Delete Past History</button>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Session</th>
            <th>Date</th>
            <th>Started</th>
            <th>Ended</th>
            <th>Present</th>
            <th>Attendance</th>
            <th>Details</th>
            <th>Delete</th>
          </tr>
        </thead>
        <tbody id="historyTable"></tbody>
      </table>
    </div>
  </section>

  <a class="back" href="/dashboard">← Back to Teacher Dashboard</a>
</main>

<script>
function deleteSession(sessionId) {
  if (!confirm(`Delete session #${sessionId} and its attendance records permanently?`)) return;
  fetch(`/history/session/${sessionId}/delete`, {method:"POST"})
    .then(r=>r.json()).then(data=>{
      if (!data.success) alert(data.message || "Could not delete session.");
      loadHistory();
    }).catch(()=>alert("Could not reach the attendance server."));
}
function clearHistory() {
  if (!confirm("Delete all past (ended) sessions and their attendance records? The current active session will be kept.")) return;
  fetch("/history/delete-past", {method:"POST"})
    .then(r=>r.json()).then(data=>{
      if (!data.success) alert(data.message || "Could not clear history.");
      loadHistory();
    }).catch(()=>alert("Could not reach the attendance server."));
}
function loadHistory(){
  fetch("/history/data").then(r=>r.json()).then(data=>{
    document.getElementById("totalSessions").innerText=data.total_sessions;
    document.getElementById("totalRecords").innerText=data.total_records;
    document.getElementById("studentCount").innerText=data.student_count;

    let html="";
    if(!data.sessions.length){
      html='<tr><td colspan="8" class="empty">No attendance sessions have been saved yet.</td></tr>';
    }else{
      data.sessions.forEach(s=>{
        html += `<tr>
          <td><strong>#${s.id}</strong></td>
          <td>${s.date}</td>
          <td>${s.started}</td>
          <td>${s.ended}</td>
          <td class="present">${s.present}</td>
          <td>${s.percentage}%</td>
          <td><a class="action" href="/history/session/${s.id}">View</a></td>
          <td>${s.ended === "Running" ? "Active session" : `<button class="delete-action" onclick="deleteSession(${s.id})">Delete</button>`}</td>
        </tr>`;
      });
    }
    document.getElementById("historyTable").innerHTML=html;
  });
}
loadHistory();
</script>
</body>
</html>
"""

SESSION_HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Session Details | MCE Smart Attendance</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;background:#f4f7fb;color:#172033}
.topbar{background:#092e52;color:#fff;min-height:70px;padding:0 4%;display:flex;align-items:center;justify-content:space-between}
.brand{display:flex;align-items:center;gap:12px;font-weight:800}.logo{width:40px;height:40px;border-radius:12px;background:#1684b8;display:grid;place-items:center;font-size:12px}
.topbar a{color:#fff;text-decoration:none}
.wrapper{width:94%;max-width:1200px;margin:30px auto 60px}
.panel{background:#fff;border:1px solid #e4e9ef;border-radius:15px;overflow:hidden;box-shadow:0 5px 18px rgba(20,45,75,.05)}
.head{padding:25px;border-bottom:1px solid #e9edf2}.head h1{margin:0 0 8px}.muted{color:#6b778c}
table{width:100%;border-collapse:collapse}th{background:#103e67;color:#fff;padding:13px;text-align:left;font-size:13px}td{padding:13px;border-bottom:1px solid #edf0f4}
.present{color:#11844d;font-weight:900}.back{display:inline-block;margin-top:20px;text-decoration:none;color:#0b5d84;font-weight:800}.manual-btn{border:0;border-radius:7px;padding:8px 10px;font-weight:800;cursor:pointer;color:#fff;background:#0b5d84}.manual-btn.remove{background:#bd3434}
</style>
</head>
<body>
<header class="topbar"><div class="brand"><div class="logo">MCE</div><div>MCE Smart Attendance</div></div><a href="/history">← Attendance History</a></header>
<main class="wrapper">
<section class="panel">
<div class="head"><h1 id="title">Session Details</h1><div class="muted" id="meta"></div></div>
<div style="overflow-x:auto"><table>
<thead><tr><th>#</th><th>Student</th><th>Status</th><th>Marked Time</th><th>Similarity / Method</th><th>Teacher Action</th></tr></thead>
<tbody id="rows"></tbody>
</table></div>
</section>
<a class="back" href="/history">← Back to Attendance History</a>
</main>
<script>
const sessionId={{ session_id|tojson }};
function updateHistoricalAttendance(studentName, action) {
  const message = action === "mark" ? `Mark ${studentName} PRESENT in session #${sessionId}?` : `Mark ${studentName} ABSENT in session #${sessionId}?`;
  if (!confirm(message)) return;
  fetch("/manual-attendance", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({student_name:studentName, action:action, session_id:sessionId})
  }).then(async r=>({ok:r.ok,data:await r.json()})).then(result=>{
    if (!result.data.success) alert(result.data.message || "Could not update attendance.");
    loadSessionDetails();
  }).catch(()=>alert("Could not reach the attendance server."));
}
function loadSessionDetails() {
 fetch("/history/session/"+sessionId+"/data").then(r=>r.json()).then(data=>{
  if (data.error) { alert(data.error); return; }
  document.getElementById("title").innerText="Session #"+data.session.id;
  document.getElementById("meta").innerText=data.session.started+" → "+data.session.ended+" • Present "+data.session.present+" / "+data.session.total_students+" ("+data.session.percentage+"%) • Editable anytime";
  let html="";
  data.students.forEach((s,i)=>{
    const action = s.status === "PRESENT" ? "remove" : "mark";
    const label = s.status === "PRESENT" ? "Undo / Absent" : "Mark Present";
    const cls = s.status === "PRESENT" ? "manual-btn remove" : "manual-btn";
    html += `<tr><td>${i+1}</td><td><strong>${s.name}</strong></td><td class="${s.status==="PRESENT"?"present":""}">${s.status}</td><td>${s.time}</td><td>${s.method === "MANUAL" ? "Manual" : s.similarity}</td><td><button class="${cls}" onclick='updateHistoricalAttendance(${JSON.stringify(s.name)}, "${action}")'>${label}</button></td></tr>`;
  });
  document.getElementById("rows").innerHTML=html;
 }).catch(()=>alert("Could not load this session."));
}
loadSessionDetails();
</script>
</body>
</html>
"""

# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    return render_template_string(HOME_HTML)


@app.route("/dashboard")
def dashboard():
    return render_template_string(DASHBOARD_HTML)


def _start_attendance_session(source="manual"):
    """Start one session and return plain data (safe for routes and scheduler)."""
    global attendance_running, attendance_source, session_started_at, session_id, attendance_records

    if attendance_running:
        return {"success": True, "session_id": session_id, "message": "Session is already running."}

    if not start_camera():
        return {"success": False, "message": "Camera could not be opened."}

    now = datetime.now()
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO attendance_sessions (started_at) VALUES (?)",
        (now.strftime("%Y-%m-%d %H:%M:%S"),)
    )
    session_id = cur.lastrowid
    conn.commit()
    conn.close()

    attendance_records = {}
    manual_absent_students.clear()
    attendance_running = True
    attendance_source = source
    session_started_at = now
    reset_recognition()

    print(f"\nAttendance STARTED ({source}). Session ID: {session_id}")
    return {"success": True, "session_id": session_id}


@app.route("/start")
def start_attendance():
    # A dashboard click always requests a manual session. If a scheduled
    # session is already running, the helper safely returns that session.
    return jsonify(_start_attendance_session("manual"))


def _stop_attendance_session(expected_source=None):
    """Stop the active session; optionally only stop a specific session type."""
    global attendance_running, attendance_source

    if not attendance_running:
        return {"success": True, "message": "No session is running."}

    if expected_source is not None and attendance_source != expected_source:
        return {"success": False, "message": "Active session belongs to another source; left running."}

    active_session_id = session_id
    attendance_running = False
    stop_camera()

    if active_session_id is not None:
        conn = get_db()
        conn.execute(
            "UPDATE attendance_sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), active_session_id)
        )
        conn.commit()
        conn.close()

    attendance_source = None
    reset_recognition()
    print("\nAttendance STOPPED. Records saved in SQLite database.")
    return {"success": True}


@app.route("/stop")
def stop_attendance():
    return jsonify(_stop_attendance_session())


@app.route("/reset")
def reset_session():
    global attendance_records, session_started_at, session_id, manual_absent_students

    # End the current session and create a clean session if the camera is running.
    if session_id is not None:
        conn = get_db()
        conn.execute(
            "UPDATE attendance_sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), session_id)
        )
        conn.commit()
        conn.close()

    attendance_records = {}
    manual_absent_students.clear()
    session_id = None
    session_started_at = None
    reset_recognition()

    if attendance_running:
        conn = get_db()
        cur = conn.execute(
            "INSERT INTO attendance_sessions (started_at) VALUES (?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),)
        )
        session_id = cur.lastrowid
        conn.commit()
        conn.close()
        session_started_at = datetime.now()

    print("\nAttendance session RESET. A new database session is ready.")

    return jsonify({"success": True})


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def get_saved_record_count():
    conn = get_db()
    row = conn.execute("SELECT COUNT(*) AS count FROM attendance").fetchone()
    conn.close()
    return int(row["count"])


@app.route("/manual-attendance", methods=["POST"])
def manual_attendance():
    """Create or edit attendance for the current or any historical session."""
    global attendance_records, manual_absent_students, session_id, session_started_at
    payload = request.get_json(silent=True) or {}
    student_name = str(payload.get("student_name", ""))
    action = payload.get("action")
    requested_session_id = payload.get("session_id")

    if student_name not in unique_students:
        return jsonify({"success": False, "message": "Student is not in the registered student list."}), 400
    if action not in ("mark", "remove"):
        return jsonify({"success": False, "message": "Invalid attendance action."}), 400

    conn = get_db()
    target_session_id = None
    if requested_session_id not in (None, "", 0, "0"):
        try:
            target_session_id = int(requested_session_id)
        except (TypeError, ValueError):
            conn.close()
            return jsonify({"success": False, "message": "Invalid session ID."}), 400
    elif session_id is not None:
        target_session_id = int(session_id)
    else:
        latest = conn.execute("SELECT id FROM attendance_sessions ORDER BY id DESC LIMIT 1").fetchone()
        if latest:
            target_session_id = int(latest["id"])

    # If this is the first ever manual operation, create a closed manual session.
    if target_session_id is None:
        now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur = conn.execute(
            "INSERT INTO attendance_sessions (started_at, ended_at) VALUES (?, ?)",
            (now_text, None if attendance_running else now_text)
        )
        target_session_id = int(cur.lastrowid)
        if not attendance_running:
            session_id = target_session_id
            session_started_at = datetime.now()
            attendance_records = {}
            manual_absent_students.clear()

    session_row = conn.execute(
        "SELECT id FROM attendance_sessions WHERE id = ?", (target_session_id,)
    ).fetchone()
    if session_row is None:
        conn.close()
        return jsonify({"success": False, "message": "Selected session was not found. Refresh the page and try again."}), 404

    is_live_session = (session_id is not None and int(session_id) == target_session_id)
    now = datetime.now()
    marked_at = now.strftime("%Y-%m-%d %H:%M:%S")

    if action == "mark":
        existing = conn.execute(
            "SELECT id FROM attendance WHERE session_id = ? AND student_name = ?",
            (target_session_id, student_name)
        ).fetchone()
        if existing:
            conn.close()
            return jsonify({"success": True, "message": f"{student_name} is already PRESENT in session #{target_session_id}.", "session_id": target_session_id})
        conn.execute(
            "INSERT INTO attendance (session_id, student_name, marked_at, similarity, method) VALUES (?, ?, ?, ?, 'MANUAL')",
            (target_session_id, student_name, marked_at, 1.0)
        )
        if is_live_session:
            manual_absent_students.discard(student_name)
            attendance_records[student_name] = {
                "status": "PRESENT", "time": now.strftime("%H:%M:%S"),
                "similarity": 1.0, "method": "MANUAL"
            }
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{student_name} marked PRESENT in session #{target_session_id}.", "session_id": target_session_id})

    conn.execute(
        "DELETE FROM attendance WHERE session_id = ? AND student_name = ?",
        (target_session_id, student_name)
    )
    if is_live_session:
        attendance_records.pop(student_name, None)
        if attendance_running:
            # Prevent the live AI from immediately undoing the teacher's correction.
            manual_absent_students.add(student_name)
    conn.commit()
    conn.close()
    return jsonify({"success": True, "message": f"{student_name} marked ABSENT in session #{target_session_id}.", "session_id": target_session_id})


@app.route("/attendance")
def attendance():
    """Return attendance for the current session, or latest session when camera is off."""
    global attendance_records
    conn = get_db()
    selected_session_id = session_id
    if selected_session_id is None:
        latest = conn.execute("SELECT id FROM attendance_sessions ORDER BY id DESC LIMIT 1").fetchone()
        selected_session_id = int(latest["id"]) if latest else None

    selected_records = {}
    if selected_session_id is not None:
        rows = conn.execute(
            "SELECT student_name, marked_at, similarity, method FROM attendance WHERE session_id = ?",
            (selected_session_id,)
        ).fetchall()
        selected_records = {row["student_name"]: row for row in rows}
        if session_id is not None and int(session_id) == int(selected_session_id):
            # Keep the in-memory cache in sync with SQLite for live AI processing.
            attendance_records = {
                name: {"status": "PRESENT", "time": row["marked_at"][11:19],
                       "similarity": row["similarity"], "method": row["method"] or "AI"}
                for name, row in selected_records.items()
            }

    students = []
    for student in unique_students:
        if student in selected_records:
            record = selected_records[student]
            students.append({
                "name": student, "status": "PRESENT",
                "time": record["marked_at"][11:19],
                "similarity": record["similarity"],
                "method": record["method"] or "AI"
            })
        else:
            students.append({"name": student, "status": "ABSENT", "time": "-", "similarity": "-", "method": "-"})

    present_count = len(selected_records)
    total_count = len(unique_students)
    absent_count = total_count - present_count
    percentage = round((present_count / total_count) * 100, 1) if total_count else 0

    selected_session = None
    if selected_session_id is not None:
        selected_session = conn.execute(
            "SELECT started_at, ended_at FROM attendance_sessions WHERE id = ?",
            (selected_session_id,)
        ).fetchone()
    total_saved = conn.execute("SELECT COUNT(*) AS count FROM attendance").fetchone()["count"]
    conn.close()

    session_time = selected_session["started_at"][11:19] if selected_session else "Not started"
    if selected_records:
        last_student = max(selected_records.items(), key=lambda item: item[1]["marked_at"])[0]
        last_attendance = f"{last_student} • {selected_records[last_student]['marked_at'][11:19]}"
    else:
        last_attendance = "-"

    return jsonify({
        "running": attendance_running, "students": students,
        "total": total_count, "present": present_count, "absent": absent_count,
        "percentage": percentage, "last_name": last_name,
        "last_similarity": round(float(last_similarity), 3),
        "last_votes": last_vote_text, "session_time": session_time,
        "last_attendance": last_attendance, "session_id": selected_session_id,
        "session_ended": bool(selected_session and selected_session["ended_at"]),
        "database": "SQLite", "saved_records": int(total_saved)
    })


@app.route("/history")
def history():
    return render_template_string(HISTORY_HTML)


@app.route("/history/data")
def history_data():
    conn = get_db()
    rows = conn.execute("""
        SELECT
            s.id,
            s.started_at,
            s.ended_at,
            COUNT(a.id) AS present
        FROM attendance_sessions s
        LEFT JOIN attendance a ON a.session_id = s.id
        GROUP BY s.id
        ORDER BY s.id DESC
    """).fetchall()

    total_records = conn.execute(
        "SELECT COUNT(*) AS count FROM attendance"
    ).fetchone()["count"]
    conn.close()

    sessions = []
    total_students = len(unique_students)

    for row in rows:
        started = row["started_at"]
        ended = row["ended_at"] or "Running"
        present = int(row["present"])
        percentage = round((present / total_students) * 100, 1) if total_students else 0

        sessions.append({
            "id": row["id"],
            "date": started[:10],
            "started": started[11:19],
            "ended": ended[11:19] if ended != "Running" else "Running",
            "present": present,
            "percentage": percentage
        })

    return jsonify({
        "total_sessions": len(sessions),
        "total_records": int(total_records),
        "student_count": total_students,
        "sessions": sessions
    })


@app.route("/history/session/<int:requested_session_id>/delete", methods=["POST"])
def delete_history_session(requested_session_id):
    global session_id, session_started_at, attendance_records, manual_absent_students
    # Do not allow deleting the session that is currently running.
    if requested_session_id == session_id and attendance_running:
        return jsonify({"success": False, "message": "Stop the active session before deleting it."}), 400

    conn = get_db()
    exists = conn.execute("SELECT id FROM attendance_sessions WHERE id = ?", (requested_session_id,)).fetchone()
    if exists is None:
        conn.close()
        return jsonify({"success": False, "message": "Session not found."}), 404
    conn.execute("DELETE FROM attendance WHERE session_id = ?", (requested_session_id,))
    conn.execute("DELETE FROM attendance_sessions WHERE id = ?", (requested_session_id,))
    conn.commit()
    conn.close()
    if requested_session_id == session_id and not attendance_running:
        session_id = None
        session_started_at = None
        attendance_records = {}
        manual_absent_students.clear()
        reset_recognition()
    return jsonify({"success": True})


@app.route("/history/delete-past", methods=["POST"])
def delete_past_history():
    """Delete ended sessions only; preserve the active session if there is one."""
    global session_id, session_started_at, attendance_records, manual_absent_students
    conn = get_db()
    if attendance_running and session_id is not None:
        conn.execute("DELETE FROM attendance WHERE session_id IN (SELECT id FROM attendance_sessions WHERE ended_at IS NOT NULL)")
        conn.execute("DELETE FROM attendance_sessions WHERE ended_at IS NOT NULL")
    else:
        conn.execute("DELETE FROM attendance")
        conn.execute("DELETE FROM attendance_sessions")
        session_id = None
        session_started_at = None
        attendance_records = {}
        manual_absent_students.clear()
        reset_recognition()
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@app.route("/history/session/<int:requested_session_id>")
def history_session(requested_session_id):
    return render_template_string(
        SESSION_HTML,
        session_id=requested_session_id
    )


@app.route("/history/session/<int:requested_session_id>/data")
def history_session_data(requested_session_id):
    conn = get_db()

    session = conn.execute(
        "SELECT id, started_at, ended_at FROM attendance_sessions WHERE id = ?",
        (requested_session_id,)
    ).fetchone()

    if session is None:
        conn.close()
        return jsonify({"error": "Session not found"}), 404

    records = conn.execute(
        "SELECT student_name, marked_at, similarity, method FROM attendance WHERE session_id = ?",
        (requested_session_id,)
    ).fetchall()

    conn.close()

    present_by_student = {
        row["student_name"]: row for row in records
    }

    students = []
    for student in unique_students:
        if student in present_by_student:
            row = present_by_student[student]
            students.append({
                "name": student,
                "status": "PRESENT",
                "time": row["marked_at"][11:19],
                "similarity": row["similarity"],
                "method": row["method"] if "method" in row.keys() else "AI"
            })
        else:
            students.append({
                "name": student,
                "status": "ABSENT",
                "time": "-",
                "similarity": "-",
                "method": "-"
            })

    present = len(records)
    total = len(unique_students)
    percentage = round((present / total) * 100, 1) if total else 0

    return jsonify({
        "session": {
            "id": session["id"],
            "started": session["started_at"],
            "ended": session["ended_at"] or "Running",
            "present": present,
            "total_students": total,
            "percentage": percentage
        },
        "students": students
    })



# ============================================================
# AUTOMATIC TIMETABLE SCHEDULER (MCE 5th Semester, 2026-27)
# All times are local Mac system time. Breaks and lunch are deliberately
# absent from this schedule, so attendance cannot run during those periods.
# ============================================================

# weekday: Monday=0 ... Saturday=5. Each entry is (start, end, subject code).
# Transcribed from the supplied MCE 5th-semester timetable.
CLASS_TIMETABLE = {
    0: [("09:30", "10:30", "24AI508"), ("11:00", "12:00", "24AI503"), ("12:00", "13:00", "24AI502"), ("14:00", "15:00", "24AI505A"), ("15:00", "17:00", "24EVS")],
    1: [("09:30", "10:30", "24AI501"), ("11:00", "13:00", "24AI504"), ("14:00", "16:00", "24AI506")],
    2: [("09:30", "10:30", "24AI505A"), ("11:00", "12:00", "24AI504"), ("12:00", "13:00", "24AI502"), ("14:00", "16:00", "24AI506")],
    3: [("11:00", "12:00", "24AI501"), ("12:00", "13:00", "24AI504"), ("14:00", "16:00", "24AI503"), ("16:30", "18:30", "24NYP3")],
    4: [("09:30", "10:30", "24AI508"), ("11:00", "12:00", "24AI502"), ("12:00", "13:00", "24AI501"), ("14:00", "16:00", "25AIL507")],
    5: [("09:30", "10:30", "24AI503"), ("11:00", "12:00", "24AI505A"), ("12:00", "13:00", "24AI508")],
}

# Check frequently so start/stop happens close to the timetable boundary.
# No grace period is added: that would risk extending attendance into breaks.
SCHEDULER_POLL_SECONDS = 5
_scheduler_thread = None
_scheduler_lock = threading.Lock()
_scheduler_active_key = None

def _minutes(hhmm):
    hour, minute = map(int, hhmm.split(":"))
    return hour * 60 + minute

def _scheduled_class(now=None):
    now = now or datetime.now()
    if now.weekday() not in CLASS_TIMETABLE:
        return None
    minute = now.hour * 60 + now.minute
    for start, end, code in CLASS_TIMETABLE[now.weekday()]:
        if _minutes(start) <= minute < _minutes(end):
            return (now.strftime("%Y-%m-%d"), now.weekday(), start, end, code)
    return None

def _scheduler_loop():
    global _scheduler_active_key
    while True:
        try:
            slot = _scheduled_class()
            key = slot if slot is not None else None
            with _scheduler_lock:
                # Stop only sessions that the timetable itself started.
                # A teacher-started manual session is left untouched, even
                # outside class hours or during a scheduled break.
                if attendance_running and attendance_source == "scheduled" and key != _scheduler_active_key:
                    _stop_attendance_session(expected_source="scheduled")
                    _scheduler_active_key = None

                # Start a scheduled session only when no session is active.
                if slot is not None and not attendance_running:
                    result = _start_attendance_session("scheduled")
                    if result.get("success"):
                        _scheduler_active_key = key
                        print(f"[TIMETABLE] Started {slot[4]} ({slot[2]}–{slot[3]}).")
                    else:
                        _scheduler_active_key = None
                        print(f"[TIMETABLE] Could not start {slot[4]}: {result.get('message', 'unknown error')}")
        except Exception as exc:
            print(f"[TIMETABLE] Scheduler error: {exc}")
        time.sleep(SCHEDULER_POLL_SECONDS)

def start_timetable_scheduler():
    global _scheduler_thread
    if _scheduler_thread and _scheduler_thread.is_alive():
        return
    _scheduler_thread = threading.Thread(target=_scheduler_loop, name="timetable-scheduler", daemon=True)
    _scheduler_thread.start()
    print("[TIMETABLE] Automatic timetable scheduler enabled (Monday–Saturday).")

# ============================================================
# CLEANUP
# ============================================================

@atexit.register
def cleanup():
    global attendance_running
    attendance_running = False
    stop_camera()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("WEBSITE READY")
    print("=" * 70)
    print("Front page:")
    print("http://127.0.0.1:5000")
    print("\nTeacher dashboard:")
    print("http://127.0.0.1:5000/dashboard")
    print("\nStable recognition:")
    print(f"Similarity threshold: {THRESHOLD:.3f}")
    print(f"Minimum best-vs-second margin: {MIN_SCORE_MARGIN:.3f}")
    print(f"{MIN_VOTES} votes out of {HISTORY_SIZE} frames required")
    print("\nDuplicate attendance is prevented.")
    print("=" * 70)

    start_timetable_scheduler()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
