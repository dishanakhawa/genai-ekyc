import psycopg2
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil, os
from dotenv import load_dotenv
from PIL import Image
from pdf2image import convert_from_path

from engine.app_client import extract_fields
from engine.biometric_matcher import match_faces
from engine.liveness_check import check_liveness
from utils.validator import validate_fields
from engine.decision import make_decision

load_dotenv()
app = FastAPI(title="eKYC GenAI API")

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                    allow_methods=["*"], allow_headers=["*"])


def ensure_jpg(filepath: str) -> str:
    """Convert any uploaded file (PDF, WebP, PNG, etc.) to JPG"""

    if filepath.lower().endswith('.pdf'):
        poppler_path = os.getenv("POPPLER_PATH")
        pages = convert_from_path(filepath, dpi=400, poppler_path=poppler_path)
        new_path = filepath.rsplit('.', 1)[0] + "_converted.jpg"
        pages[0].save(new_path, "JPEG")
        os.remove(filepath)
        return new_path

    if filepath.lower().endswith(('.jpg', '.jpeg', '.jfif')):
        return filepath

    img = Image.open(filepath)
    if img.mode != "RGB":
        img = img.convert("RGB")

    new_path = filepath.rsplit('.', 1)[0] + "_converted.jpg"
    img.save(new_path, "JPEG")
    os.remove(filepath)
    return new_path


def log_to_db(decision, fields, doc_type):
    """Audit log to PostgreSQL - DPDP compliant (masked fields only, no raw images)"""
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL"))
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMP DEFAULT NOW(),
                doc_type VARCHAR(20),
                masked_doc_number VARCHAR(50),
                name VARCHAR(100),
                verdict VARCHAR(20),
                score INTEGER,
                reason TEXT
            )
        """)
        cur.execute("""
            INSERT INTO audit_log (doc_type, masked_doc_number, name, verdict, score, reason)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (doc_type, fields.get("doc_number"), fields.get("name"),
              decision["verdict"], decision["confidence_score"], decision["reason"]))
        conn.commit()
        cur.close()
        conn.close()
        print("=== AUDIT LOG SAVED TO POSTGRESQL ===")
    except Exception as e:
        print(f"=== DB LOGGING FAILED (non-blocking): {e} ===")


@app.get("/")
def root():
    return {"message": "eKYC GenAI API is running"}


@app.post("/kyc/verify")
async def verify_kyc(
    id_doc: UploadFile = File(...),
    selfie: UploadFile = File(...),
    doc_type: str = Form(...)
):
    id_path = f"temp_id_{id_doc.filename}"
    selfie_path = f"temp_selfie_{selfie.filename}"

    with open(id_path, "wb") as f:
        shutil.copyfileobj(id_doc.file, f)
    with open(selfie_path, "wb") as f:
        shutil.copyfileobj(selfie.file, f)

    id_path = ensure_jpg(id_path)
    selfie_path = ensure_jpg(selfie_path)

    try:
        fields     = extract_fields(id_path, doc_type)
        validation = validate_fields(fields, doc_type)
        face       = match_faces(id_path, selfie_path)
        liveness   = check_liveness(selfie_path)
        decision   = make_decision(validation, face, liveness)

        log_to_db(decision, validation["sanitized_fields"], doc_type)

        return {
            "status": "success",
            "extracted_fields": validation["sanitized_fields"],
            "face_match": face,
            "liveness_check": liveness,
            "decision": decision
        }
    finally:
        if os.path.exists(id_path):
            os.remove(id_path)
        if os.path.exists(selfie_path):
            os.remove(selfie_path)
        if os.path.exists("temp_id_face.jpg"):
            os.remove("temp_id_face.jpg")