# AgriScan — Crop Leaf Disease Detection

A self-contained Python & Streamlit prototype for **crop leaf disease detection**, visual lesion highlighting, and recommended farming treatment steps using **OpenCV**, **PIL**, and **NumPy**. Developed as part of the academic project **“Crop Disease Detection Using Machine Learning”** at **MCKV Institute of Engineering**.

---

## Academic Project Details

- **Institution:** MCKV Institute of Engineering — Department of Computer Science and Engineering
- **Programme:** B.Tech in Computer Science and Engineering (2nd Year | 4th Semester | Section: `CSE-2`)
- **Project Topic:** Crop Disease Detection Using Machine Learning
- **Project Guide:** Mr. Puspen Lahiri

### Group Members

| Sl. | Name | Roll Number |
| :---: | :--- | :--- |
| 01 | Sayantan Samanta | `BTECH/CSE/24/104` |
| 02 | Rajdip Das | `BTECH/CSE/24/096` |
| 03 | Sayan Kumar | `BTECH/CSE/24/114` |
| 04 | Shreya Ghosh | `BTECH/CSE/24/122` |
| 05 | Ritabrata Chakraborty | `BTECH/CSE/24/099` |
| 06 | Saurav Kumar | `BTECH/CSE/24/108` |

---

## Problem Statement & Objectives

Crop diseases caused by fungi, bacteria, viruses, pests, and environmental stress can spread rapidly and reduce yield when not identified early. Traditional visual inspection is time-consuming, hard to scale across large fields, and limited by access to agricultural specialists.

The project aims to build an accessible, modular computer-vision and machine-learning workflow that:

- Accepts leaf images and performs automated preprocessing & segmentation with OpenCV.
- Distinguishes healthy foliage from common disease patterns (spots, lesions, discoloration, texture).
- Outputs the predicted condition, a confidence score, severity estimate, and visual highlights of affected regions.
- Provides a clean, extensible foundation that can scale to additional crops, diseases, and CNN/transfer-learning models.

---

## Live Prototype Features (`app.py`)

This repository ships an immediately runnable, self-contained **prototype** requiring no large external datasets, pretrained weights, or GPU:

- **Dark Green Agricultural Dashboard Theme** — Cohesive dark-green UI configured via `.streamlit/config.toml` and custom CSS.
- **Prominent Main-Page Uploader & Quick-Test Buttons** — Upload any `.jpg`, `.jpeg`, or `.png` leaf image right on the main page, or click **`Healthy Leaf`**, **`Early Blight`**, or **`Leaf Spot`** to auto-generate and analyze synthetic test leaves instantly.
- **Local Synthetic Sample Generator (`generate_samples.py`)**:
  - `samples/healthy_leaf.png` — Vibrant uniform foliage with natural midrib and lateral venation.
  - `samples/early_blight_leaf.png` — Large concentric target-spot lesions (*Alternaria*-style) with broad chlorotic yellow halos.
  - `samples/leaf_spot_leaf.png` — Discrete dark-rimmed circular spots (*Septoria*/*Cercospora*-style) with pale necrotic centers.
- **OpenCV / NumPy Feature Extraction**:
  - Hybrid LAB border-background + HSV vegetation leaf ROI segmentation (with hole filling so internal lesions stay inside the mask).
  - 36-bin HSV Hue and 32-bin RGB color histograms, Excess Green Index (`ExG`), healthy green %, chlorosis %, necrotic lesion %, hue std dev, and entropy.
  - Connected-component lesion morphology (spot count, density, area %, circularity, halo-to-lesion ratio), radial concentric-ring score, Laplacian variance, local std dev, and Sobel gradients.
- **Visual Disease Highlighting & Charts**:
  - Side-by-side **Original Leaf**, **Affected Area Highlight** (amber chlorotic halos + crimson necrotic tissue), and **Annotated Lesions** (contours, bounding boxes, and IDs).
  - Dedicated **Segmentation Masks** and **Extracted Feature Vector** tabs, plus Matplotlib probability, tissue composition, and color histogram charts.
- **Recommended Farming Treatment Steps** — Actionable Immediate Field Actions, Organic & Biological Options, Conventional/Chemical Controls, Preventive Cultural Practices, and Monitoring Schedule.

---

## Project Structure

```text
crop-leaf-disease-detection/
├── .streamlit/
│   └── config.toml          # Dark green agricultural Streamlit theme
├── samples/                 # Generated test leaves (auto-created if missing)
│   ├── healthy_leaf.png
│   ├── early_blight_leaf.png
│   └── leaf_spot_leaf.png
├── app.py                   # Main Streamlit dashboard & OpenCV analysis pipeline
├── generate_samples.py      # Procedural synthetic leaf image generator
├── requirements.txt         # Minimal Python dependencies
├── .gitignore               # Python / Streamlit / IDE ignore rules
└── README.md                # Documentation & academic project report summary
```

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/crop-leaf-disease-detection.git
cd crop-leaf-disease-detection
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate sample leaf images (optional)

```bash
python generate_samples.py
```

*(Note: `app.py` also generates missing sample images automatically when needed.)*

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (default: `http://localhost:8501`).

---

## How the Current Prototype Classifies Leaves

| Condition | Key Visual Signatures |
| :--- | :--- |
| **Healthy** | High healthy-green leaf ratio, positive Excess Green Index (`ExG`), narrow hue spread, and minimal necrotic/chlorotic area. |
| **Early Blight** | Fewer large necrotic patches, broad surrounding yellow chlorotic halos (`halo_to_lesion_ratio`), and elevated concentric-ring texture energy. |
| **Leaf Spot** | Numerous discrete small-to-medium circular spots, high circularity/spot density, and narrower halos compared to Early Blight. |

Raw affinity scores are passed through a temperature-scaled softmax to produce class probabilities, a confidence score, and a severity tier (`Minimal / Healthy`, `Low`, `Moderate`, `High`, or `Severe`).

---

## Future Scope (from the Project Report)

1. **Deep Learning & Expanded Datasets** — Train CNN / transfer-learning models (TensorFlow/Keras or PyTorch) on labelled datasets such as **PlantVillage** to support more crops and disease classes.
2. **Real-Time Mobile Detection** — Package lightweight/quantized models for smartphone capture and field use.
3. **Complex Background Segmentation** — Object detection and segmentation to isolate leaves in cluttered real-world photos.
4. **Explainable AI** — Add Grad-CAM / saliency maps to visualize regions influencing deep-learning predictions.
5. **Field & Environmental Integration** — Combine image analysis with weather, soil, crop age, and location data, or drone-based monitoring.
6. **Continuous Expert-Verified Feedback** — Incorporate field-collected, agronomist-verified images to reduce overfitting and background bias.

---

## References

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
2. Sladojevic, S., Arsenovic, M., Anderla, A., Culibrk, D., & Stefanovic, D. (2016). *Deep Neural Networks Based Recognition of Plant Diseases by Leaf Image Classification.* Computational Intelligence and Neuroscience, 2016, Article 3289801. https://doi.org/10.1155/2016/3289801
3. Ferentinos, K. P. (2018). *Deep learning models for plant disease detection and diagnosis.* Computers and Electronics in Agriculture, 145, 311–318. https://doi.org/10.1016/j.compag.2018.01.009
4. Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). *A comparative study of fine-tuning deep learning models for plant disease identification.* Computers and Electronics in Agriculture, 161, 272–279. https://doi.org/10.1016/j.compag.2018.03.032
5. Kamilaris, A., & Prenafeta-Boldú, F. X. (2018). *Deep learning in agriculture: A survey.* Computers and Electronics in Agriculture, 147, 70–90. https://doi.org/10.1016/j.compag.2018.02.016
6. Hasan, R. I., Yusuf, S. M., & Alzubaidi, L. (2020). *Review of the State of the Art of Deep Learning for Plant Diseases: A Broad Analysis and Discussion.* Plants, 9(10), 1302. https://doi.org/10.3390/plants9101302
7. Liu, J., & Wang, X. (2021). *Plant diseases and pests detection based on deep learning: A review.* Plant Methods, 17, 22. https://doi.org/10.1186/s13007-021-00722-9
8. Nigam, S., & Jain, R. (2020). *Plant disease identification using Deep Learning: A review.* The Indian Journal of Agricultural Sciences, 90(2), 249–257. https://doi.org/10.56093/ijas.v90i2.98996

---

## Disclaimer

This application is a **preliminary screening and educational prototype** based on deterministic OpenCV/NumPy computer-vision heuristics. It is not a certified plant pathology diagnostic tool and should not replace laboratory testing or advice from a licensed agronomist or agricultural extension service. Always verify local regulations and follow product label directions before applying any crop protection chemical.
