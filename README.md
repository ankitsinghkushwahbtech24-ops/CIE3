# Fake News Detection Using Hybrid CNN-BiLSTM with Attention Mechanism

> **RV University, Bangalore** — CIE 3 Project | IEEE Research Paper Submission

---

## 📌 Abstract

The increasing consumption of online news has made it easier for misleading information to spread rapidly across digital platforms. This project introduces a hybrid deep learning model that combines **Convolutional Neural Networks (CNN)**, **Bidirectional LSTM (BiLSTM)**, and a **Multi-Head Attention Mechanism** to classify news articles as fake or real.

In addition to learned deep features, handcrafted linguistic indicators such as capitalization ratio, sentiment polarity, and subjectivity score are incorporated. The model was evaluated on a dataset of **44,898 news articles** and achieved a classification accuracy of **98.94%**.

---

## 👥 Authors

| Name | Department | Institution |
|------|-----------|-------------|
| Abhisek Kushwah | CSE | RV University, Bangalore |
| Amartya Majumder | CSE | RV University, Bangalore |
| Adithya Anand | CSE | RV University, Bangalore |
| Ankit Singh Kushwah | CSE | RV University, Bangalore |

---

## 🏗️ Project Structure

```
fake-news-detection/
├── README.md                    # Project overview and setup guide
├── requirements.txt             # Python dependencies
├── data/
│   ├── sample_data.csv          # Sample/dummy data (50 rows)
│   └── README_data.md           # Dataset description and download links
├── notebooks/
│   └── fake_news_detection.ipynb  # Full Jupyter Notebook (EDA + Training)
├── src/
│   ├── preprocess.py            # Text cleaning and feature engineering
│   ├── model.py                 # CNN-BiLSTM-Attention model definition
│   ├── train.py                 # Training script
│   └── predict.py               # Inference / prediction script
├── results/
│   ├── confusion_matrix.png     # Confusion matrix plot
│   ├── accuracy_curve.png       # Training accuracy vs epochs
│   ├── loss_curve.png           # Training loss vs epochs
│   └── classification_report.txt  # Precision, Recall, F1-score
└── report.pdf                   # Final IEEE-format research paper
```

---

## ⚙️ Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip or conda

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/fake-news-detection.git
cd fake-news-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
The full dataset (True.csv and Fake.csv) is publicly available on Kaggle:
- 🔗 [Fake and Real News Dataset – Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

Place both files inside the `data/` directory.

### 4. Run Training
```bash
python src/train.py
```

### 5. Run Prediction on Custom Text
```bash
python src/predict.py --text "Your news article text here"
```

### 6. Launch the Jupyter Notebook
```bash
jupyter notebook notebooks/fake_news_detection.ipynb
```

---

## 🧠 Model Architecture

```
Input Text
    │
    ▼
[Embedding Layer] (vocab=10000, dim=64)
    │
    ▼
[CNN Layer] (64 filters, kernel=5) + MaxPooling
    │
    ▼
[BiLSTM Layer] (64 units, bidirectional)
    │
    ▼
[Multi-Head Attention] + Residual + LayerNorm
    │
    ▼
[Global Average Pooling]
    │
[Handcrafted Features] ──► [Dense Layer]
    │                              │
    └──────────[Concatenate]───────┘
                    │
               [Dropout 0.3]
                    │
            [Sigmoid Output]
                    │
         Fake (0) / Real (1)
```

---

## 📊 Results

| Metric | Fake News | Real News |
|--------|-----------|-----------|
| Precision | 0.99 | 0.99 |
| Recall | 0.99 | 0.99 |
| F1-Score | 0.99 | 0.99 |
| **Overall Accuracy** | **98.94%** | |

---

## 🔧 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Vocabulary Size | 10,000 |
| Sequence Length | 200 |
| Embedding Dimension | 64 |
| CNN Filters | 64 |
| Kernel Size | 5 |
| Epochs | 5 |
| Batch Size | 64 |
| Dropout Rate | 0.3 |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |

---

## 📄 Paper

The IEEE-format research paper is available in [`report.pdf`](./report.pdf).

---

## 📜 License

This project is submitted as part of academic coursework at RV University. All rights reserved by the authors.
