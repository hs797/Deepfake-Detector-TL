# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```



### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video


---

## 🧑‍💻 My Approach (Proposed Methodology)

**Contributor:** <Hitesh> ([@hs797](https://github.com/hs797))

> This is an initial draft and will be refined as I progress through the weeks.

### Pipeline Overview
1. **Input:** image or short video uploaded through the web app
2. **Frame sampling (video):** extract N evenly spaced frames using OpenCV
3. **Face detection and cropping:** MediaPipe Face Detector (MTCNN as a fallback or comparison)
4. **Classification:** pre-trained deepfake classifier from HuggingFace, run on each cropped face
5. **Aggregation (video):** combine per-frame scores (mean / max / majority vote) into one verdict
6. **Output:** Real vs. AI-Manipulated label with a confidence score

### Planned Tech Stack
Python, OpenCV, MediaPipe, PyTorch, HuggingFace `transformers`, Streamlit (or Gradio)

### Models to Explore
- Primary: a pre-trained HuggingFace deepfake image classifier (to be finalized)
- Comparison (Week 3): a second model, to compare accuracy and false positives

### Evaluation Plan
- Accuracy, precision, recall, F1-score, confusion matrix
- Test on a small subset of FaceForensics++ / Celeb-DF / Kaggle deepfake data
- Analyze failure cases (compression, lighting, side-profile faces)

### Timeline
| Week | Focus |
|------|-------|
| 1 | Setup, OpenCV and PyTorch basics, frame extraction and face cropping |
| 2 | Run a pre-trained detector, build the Streamlit image app |
| 3 | Video pipeline, score aggregation, model comparison, metrics |
| 4 | Deploy to HuggingFace Spaces / Streamlit Cloud, demo video, final README |

### Planned Extras (optional)
- Grad-CAM heatmaps to highlight suspicious facial regions
- Confidence threshold slider in the UI

### Week 1 Notes
### Image representation: 
An image is a grid of pixels, stored as a NumPy array of shape (H, W, 3), with values 0-255 (uint8).
The 3 channels are the colors. OpenCV orders them BGR, matplotlib expects RGB, so you convert with cv2.cvtColor.

### Image operations:
Resizing with cv2.resize, which takes (width, height).
Cropping with NumPy slicing img[y1:y2, x1:x2] (rows first).
What I saw when the plane was resized to 224x224 (the aspect ratio changed).

### Image to Tensor:
PyTorch expects (C, H, W), so permute(2, 0, 1) reorders (H, W, 3) to (3, H, W).
Dividing by 255 scales values to the 0 to 1 range that models expect.

