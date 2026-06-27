import cv2

def crop_face_from_id(id_image_path: str) -> str:
    """Crop face from ID card using Haar Cascade. Returns path, or raises if not found."""
    img = cv2.imread(id_image_path)
    if img is None:
        raise ValueError(f"Could not read image: {id_image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) == 0:
        raise ValueError("No face detected on ID card via Haar Cascade")

    x, y, w, h = faces[0]
    padding = int(0.2 * w)  # 20% padding around detected face
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(img.shape[1], x + w + padding)
    y2 = min(img.shape[0], y + h + padding)
    face_crop = img[y1:y2, x1:x2]