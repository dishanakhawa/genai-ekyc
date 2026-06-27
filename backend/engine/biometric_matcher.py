from deepface import DeepFace
from engine.vision_processor import crop_face_from_id


def match_faces(id_image_path: str, selfie_path: str) -> dict:
    """
    Match ID photo vs selfie. Tries cropped face first (Haar Cascade via OpenCV).
    Falls back to letting DeepFace detect the face directly on the full ID image
    using a more robust backend (mtcnn) if the crop fails - handles holograms,
    watermarks, and low-quality ID photos.
    """
    try:
        id_face_path = crop_face_from_id(id_image_path)
        result = DeepFace.verify(
            img1_path=id_face_path,
            img2_path=selfie_path,
            model_name="Facenet",
            detector_backend="opencv",
            enforce_detection=True
        )
    except (ValueError, Exception):
        # Fallback: let DeepFace detect directly on full ID image with a stronger backend
        result = DeepFace.verify(
            img1_path=id_image_path,
            img2_path=selfie_path,
            model_name="Facenet",
            detector_backend="mtcnn",
            enforce_detection=False
        )

    return {
        "match": bool(result["verified"]),
        "confidence": round((1 - result["distance"]) * 100, 2),
        "threshold": result["threshold"]
    }