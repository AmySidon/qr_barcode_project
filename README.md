Final Project: QR and Barcode Detection
Amy Sidon - 4337 - Dec 11, 2025
------------------------------------------------
Objective:
This project implements two computer vision pipelines:

**QR Code Detection** using OpenCV’s built-in `QRCodeDetector`
**Barcode Detection** using classical computer vision techniques  
   (gradients, morphology, contour analysis, rotated bounding boxes)

QR detection is fully operational.  
Barcode detection is partially successful due to the limitations of classical CV in real-world images.
------------------------------------------------
🛠 Setup Instructions

1. Install Dependencies:
    pip install -r requirements.txt

If that doesn't work use a virtual environment:
    1.1 Create a virtual environment
    python3 -m venv venv

    1.2 Activate it
    Mac/Linux: 
        source venv/bin/activate
    Windows:
        venv\Scripts\activate

    1.3 Install Dependencies
    pip install -r requirements.txt

2. Run the Project:
    python3 main.py

This will:
    - Load a sample image  
    - Run both detectors (QR + Barcode)  
    - Display the output  
    - Save results to  output/detections.jpg


