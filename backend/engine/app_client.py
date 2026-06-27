import pytesseract
from PIL import Image
import requests, re, json, os
from dotenv import load_dotenv

load_dotenv()

pytesseract.pytesseract.tesseract_cmd = os.getenv(
    "TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

OLLAMA_URL = "http://localhost:11434/api/generate"


def extract_raw_text(image_path: str) -> str:
    """Tesseract OCR with PSM 11 - handles sparse/multi-column ID layouts"""
    img = Image.open(image_path)
    return pytesseract.image_to_string(img, config='--psm 11')


def repair_json(raw_json: str) -> dict:
    """Try progressively more aggressive fixes for malformed JSON from small LLMs"""

    try:
        return json.loads(raw_json)
    except json.JSONDecodeError:
        pass

    repaired = raw_json
    quote_count = repaired.count('"')
    if quote_count % 2 != 0:
        repaired += '"'

    open_braces = repaired.count('{')
    close_braces = repaired.count('}')
    repaired += '}' * (open_braces - close_braces)

    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    last_comma = repaired.rfind(',')
    if last_comma != -1:
        truncated = repaired[:last_comma] + '}'
        try:
            return json.loads(truncated)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON even after repair attempts: {raw_json}")


def safe_parse_fields(raw_text: str) -> dict:
    """Last-resort field extraction using regex - salvages valid fields even if
    the model produced broken syntax (e.g. string concatenation) in one field"""
    result = {"name": None, "dob": None, "doc_number": None, "gender": None, "address": None}

    for field in result.keys():
        pattern = rf'"{field}"\s*:\s*"([^"]*)"'
        match = re.search(pattern, raw_text)
        if match:
            result[field] = match.group(1)

    # Reject DOB if it's not in clean DD/MM/YYYY format
    if result["dob"] and not re.match(r'^\d{2}/\d{2}/\d{4}$', result["dob"]):
        result["dob"] = None

    return result


def extract_fields(image_path: str, doc_type: str) -> dict:
    raw_text = extract_raw_text(image_path)

    print("=== RAW OCR TEXT ===")
    print(raw_text)
    print("=== END RAW OCR TEXT ===")

    if not raw_text.strip():
        raise Exception("OCR found no text in image - check image quality")

    raw_text = raw_text[:800]

    doc_hint = ""
    if doc_type == "pan":
        doc_hint = """Note: PAN cards show TWO names - the cardholder's name appears FIRST,
and the father's name appears SECOND, right below it. Use only the FIRST name as "name".
The document number is a 10-character code like ABCDE1234F."""
    elif doc_type == "aadhaar":
        doc_hint = """Note: Aadhaar cards show ONE name near the top, followed by date of birth
and gender (Male/Female). The document number is a 12-digit number, sometimes shown in groups of 4."""

    prompt = f"""Below is raw OCR text extracted from a {doc_type} card. It may contain noise, broken lines, or scrambled order.
{doc_hint}
Extract these fields and return ONLY valid JSON, nothing else - no explanation, no markdown:
{{"name":"","dob":"DD/MM/YYYY","doc_number":"","gender":"","address":""}}
If a field is missing or unclear, use null. Do not invent data.

OCR TEXT:
{raw_text}"""

    payload = {
        "model": "phi3:mini",
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 400}
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        text = resp.json().get("response", "")

        match = re.search(r'\{.*\}', text, re.DOTALL)
        if not match:
            match = re.search(r'\{.*', text, re.DOTALL)
        if not match:
            print("=== NO JSON FOUND - USING REGEX FALLBACK ===")
            return safe_parse_fields(text)

        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            try:
                return repair_json(match.group())
            except (ValueError, json.JSONDecodeError):
                print("=== JSON REPAIR FAILED - USING REGEX FALLBACK ===")
                return safe_parse_fields(match.group())

    except requests.exceptions.ConnectionError:
        raise Exception("Cannot reach Ollama. Make sure 'ollama serve' is running.")
    except Exception as e:
        raise Exception(f"Field extraction failed: {str(e)}")