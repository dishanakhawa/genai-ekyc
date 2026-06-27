def make_decision(validation: dict, face_match: dict, liveness: dict = None) -> dict:
    score = validation["score"]
    errors = validation["errors"]
    fraud_flags = []

    if not face_match["match"]:
        fraud_flags.append("Face mismatch: selfie does not match ID photo")
        score -= 40

    if face_match["confidence"] < 60:
        fraud_flags.append("Low face match confidence")
        score -= 20

    if liveness and liveness.get("is_likely_spoof"):
        fraud_flags.append("Possible spoof detected: " + ", ".join(liveness["spoof_flags"]))
        score -= 50

    score -= len(errors) * 5
    score = max(score, 0)

    if score >= 80 and not fraud_flags:
        verdict = "APPROVED"
    elif score >= 50:
        verdict = "MANUAL_REVIEW"
    else:
        verdict = "REJECTED"

    return {
        "verdict": verdict,
        "confidence_score": score,
        "fraud_flags": fraud_flags,
        "field_errors": errors,
        "reason": fraud_flags[0] if fraud_flags else (errors[0] if errors else "All checks passed")
    }