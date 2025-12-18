import cv2
from pathlib import Path

from src.qr_detector import detect_qr_codes
from src.barcode_detector import detect_barcodes

#1 QR Code image example: "data/raw/images/0_jpg.rf.037321c43ae2572cc9082cf4851a87be.jpg"
#2 QR: "data/raw/images/0_jpg.rf.27f274e1f0f174cb7b2f1600a3f869e9.jpg"
#3 QR Dark lighting: "data/raw/images/17_jpg.rf.8302425bb644eb9f64074e59b3d5890b.jpg"
 
#1 Barcode detects nothing: "data/raw/images/05102009083_jpg.rf.fac6b0390af59c949bd10f29c40f959e.jpg"
#2 Barcode detects Text: "data/raw/images/05102009122_jpg.rf.ac22e41d33c47c51ba0082f7bea3f787.jpg"
#3 Barcode: "data/raw/images/PICfggfhT0018_JPG.rf.6165f97bc05fdbf9ffa1c9c61717d7f0.jpg"
#4 Barcode: "data/raw/images/06102009246_jpg.rf.b2d89de0efb46ad8201d65c152fd799d.jpg"
 
# ------------------------------------------------------------
# Load a test image
# ------------------------------------------------------------
image_path =  "data/raw/images/05102009122_jpg.rf.ac22e41d33c47c51ba0082f7bea3f787.jpg"

img = cv2.imread(image_path)

if img is None:
    print("ERROR: Could not load image:", image_path)
    exit()

# ------------------------------------------------------------
# Run BOTH detectors
# ------------------------------------------------------------
qr_results = detect_qr_codes(img)
barcode_results = detect_barcodes(img)

# Merge into one list
detections = qr_results + barcode_results

print("QR detections:", len(qr_results))
print("Barcode detections:", len(barcode_results))

# ------------------------------------------------------------
# Draw results on a copy of the image
# ------------------------------------------------------------
output = img.copy()

for det in detections:
    det_type = det["type"]

    # ---------------- QR CODE BOX ----------------
    if det_type == "qr_code":
        pts = det["box"]
        cv2.polylines(output, [pts], True, (0, 0, 255), 3)
        cv2.putText(output, "QR Code", 
                    (pts[0][0], pts[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # ---------------- BARCODE BOX ----------------
    elif det_type == "barcode":
        box = det["box"]
        cv2.drawContours(output, [box], 0, (0, 255, 0), 2)
        cv2.putText(output, "Barcode",
                    (box[0][0], box[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# ------------------------------------------------------------
# Save & Show Results
# ------------------------------------------------------------
cv2.imshow("Detections", output)
cv2.waitKey(0)

# Also save the output image
save_path = Path("output/detections.jpg")
cv2.imwrite(str(save_path), output)
print("Saved result to:", save_path)
