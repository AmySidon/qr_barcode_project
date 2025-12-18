import cv2
import numpy as np

def detect_barcodes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------
    # 1. Morphological Gradient (barcode-optimized)
    # ------------------------------------------------------------
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 21))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)

    # ------------------------------------------------------------
    # 2. Blur to reduce noise
    # ------------------------------------------------------------
    grad = cv2.GaussianBlur(grad, (5, 5), 0)

    # ------------------------------------------------------------
    # 3. Adaptive threshold (handles uneven lighting)
    # ------------------------------------------------------------
    thresh = cv2.adaptiveThreshold(
        grad, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        21, 10
    )

    # ------------------------------------------------------------
    # 4. Morphological Close (joins strokes into one region)
    # ------------------------------------------------------------
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    # ------------------------------------------------------------
    # 5. Clean noise
    # ------------------------------------------------------------
    closed = cv2.erode(closed, None, iterations=2)
    closed = cv2.dilate(closed, None, iterations=2)

    # ------------------------------------------------------------
    # 6. FIND CONTOURS  (this was your missing line)
    # ------------------------------------------------------------
    contours, _ = cv2.findContours(
        closed.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    results = []
    img_h, img_w = gray.shape[:2]

    # ------------------------------------------------------------
    # 7. Loop Over Contours
    # ------------------------------------------------------------
    for c in contours:

        # Skip tiny contours
        if cv2.contourArea(c) < 5000:
            continue

        # Rotated rectangle
        rect = cv2.minAreaRect(c)
        (cx, cy), (w, h), angle = rect

        if w == 0 or h == 0:
            continue

        # Normalize so width is always larger
        if w < h:
            w, h = h, w
            angle += 90

        area = w * h
        aspect = w / float(h)

        # ---------------- Filtering ----------------

        # Too big/small?
        image_area = img_w * img_h
        if area < 5000 or area > 0.5 * image_area:
            continue

        # Barcodes are long
        if aspect < 3.5:
            continue

        # ------------------------------------------------------------
        # 8. Stroke Density Test (ELIMINATES TEXT!)
        # ------------------------------------------------------------
        # Rotate the closed image so ROI is aligned
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(closed, M, (img_w, img_h))

        # Crop aligned ROI
        x2 = int(cx - w/2)
        y2 = int(cy - h/2)
        roi = rotated[max(0, y2):min(img_h, y2 + int(h)),
                      max(0, x2):min(img_w, x2 + int(w))]

        if roi.size == 0:
            continue

        # Compute vertical projection profile
        proj = np.sum(roi, axis=0)
        stroke_count = np.sum(proj > 0.5 * proj.max())

        # Text has few strokes (<15), barcode has MANY strokes.
        if stroke_count < 15:
            continue

        # ------------------------------------------------------------
        # 9. Convert rotated rectangle to box points
        # ------------------------------------------------------------
        box = cv2.boxPoints(rect)
        box = box.astype(int)

        results.append({
            "type": "barcode",
            "box": box
        })

    return results
