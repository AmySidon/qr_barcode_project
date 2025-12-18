import cv2

def detect_qr_codes(image):
    detector = cv2.QRCodeDetector()
    data, points, _ = detector.detectAndDecode(image)

    results = []

    if points is not None and data != "":
        pts = points[0].astype(int)
        results.append({
            "type": "qr_code",
            "box": pts,
            "data": data
        })

    return results
