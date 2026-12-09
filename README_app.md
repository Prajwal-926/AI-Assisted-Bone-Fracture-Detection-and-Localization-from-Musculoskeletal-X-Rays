# Fracture detection demo (Streamlit)

## 1. Get the weights from Google Drive
From `MyDrive/fracture-detection/` download and place them like this:

```
fracture_app/
├── app.py
├── requirements_app.txt
└── models/
    ├── resnet50_best.pt            <- models/resnet50_best.pt
    ├── efficientnet_b0_best.pt     <- models/efficientnet_b0_best.pt
    └── yolo_best.pt                <- yolo_runs/fracture_v8s_long/weights/best.pt (renamed)
```

## 2. Install and run
```
python -m venv venv
venv\Scripts\activate            # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements_app.txt
streamlit run app.py
```
It opens at http://localhost:8501. CPU is fine (a few seconds per image; YOLO at 960 px is the slow part).

## 3. Demo tips
- Use images from the held-out **test split** (`results/split.csv`, rows with `split == test`), not training images.
- Show one correct detection, one miss and one false alarm. Explaining the failures is what impresses examiners.
- The sidebar sliders change the classifier threshold and the YOLO confidence live.

## Optional: run the demo from Colab instead
```
!pip install -q streamlit pyngrok
# put app.py and a models/ folder in /content, then:
!streamlit run app.py &>/content/log.txt &
from pyngrok import ngrok            # needs a free ngrok authtoken
print(ngrok.connect(8501))
```
