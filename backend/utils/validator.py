from datetime import datetime
import re


def validate_fields(fields: dict, doc_type: str) -> dict:
    errors = []
    score = 100

    # Age check
    if fields.get("dob"):
        try:
            dob = datetime.strptime(fields["dob"], "%d/%m/%Y")
            age = (datetime.now() - dob).days // 365
            if age < 18:
                errors.append("Applicant under 18")
                score -= 40
        except (ValueError, TypeError):
            errors.append("Invalid DOB format")
            score -= 5
    else:
        errors.append("DOB missing")
        score -= 15

    # Aadhaar validation + masking (DPDP compliance)
    if doc_type == "aadhaar":
        num = (fields.get("doc_number") or "").replace(" ", "")
        if not re.match(r'^\d{12}$', num):
            errors.append("Invalid Aadhaar number format")
            score -= 30
        else:
            fields["doc_number"] = "XXXX-XXXX-" + num[-4:]

    # PAN validation
    elif doc_type == "pan":
        pan = fields.get("doc_number") or ""
        if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan):
            errors.append("Invalid PAN format")
            score -= 30

    # Name sanity
    name = fields.get("name") or ""
    if len(name) < 3 or len(name) > 100:
        errors.append("Name field invalid or missing")
        score -= 10

    return {
        "score": max(score, 0),
        "errors": errors,
        "sanitized_fields": fields
    }