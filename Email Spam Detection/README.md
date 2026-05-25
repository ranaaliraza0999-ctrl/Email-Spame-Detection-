# 📩 Email Spam Detection using TF‑IDF and Logistic Regression

A **machine learning project** that classifies text messages as **Spam** or **Ham (Not Spam)** using **TF‑IDF (Term Frequency–Inverse Document Frequency)** for feature extraction and **Logistic Regression** for classification.
It also provides a simple **Gradio GUI** for real‑time spam detection.

---

## 🧠 Project Overview

This project demonstrates how Natural Language Processing (NLP) can be used to identify unwanted messages automatically.
The workflow covers everything from raw data to an interactive interface:

* Data loading and inspection
* Exploratory Data Analysis (EDA)
* Text preprocessing
* Feature extraction using TF‑IDF
* Model training and evaluation
* Model saving and re‑use
* Real‑time predictions using Gradio GUI

---

## 🧰 Technologies and Libraries Used

| Library                 | Purpose                                                 |
| ----------------------- | ------------------------------------------------------- |
| **Python 3.x**          | Programming language                                    |
| **Pandas, NumPy**       | Data manipulation and analysis                          |
| **Seaborn, Matplotlib** | Data visualization                                      |
| **WordCloud**           | Visualization of frequent words                         |
| **Scikit‑learn**        | Machine learning (TF‑IDF, Logistic Regression, Metrics) |
| **Joblib**              | Model saving and loading                                |
| **Gradio**              | Interactive GUI for model testing                       |
| **re, string**          | Text preprocessing                                      |

---

## 📂 Dataset Information

* **Dataset:** `spam.csv`
* **Columns:**

  * `Category` → Label (spam or ham)
  * `Message` → Text content of the message

> The dataset contains a mix of spam and ham messages. Duplicates were detected but not removed since they did not significantly impact model accuracy.

---

## 🧩 Project Architecture

Below is a conceptual diagram of how the pipeline works:

```mermaid
graph TD
A[📥 Raw Email Data (spam.csv)] --> B[🧹 Data Cleaning & Preprocessing]
B --> C[🔠 TF‑IDF Vectorization]
C --> D[🤖 Logistic Regression Classifier]
D --> E[📊 Model Evaluation (Accuracy, F1‑Score)]
E --> F[💾 Model Export (joblib .pkl)]
F --> G[🖥️ Gradio Interface for Real‑Time Prediction]
```

This diagram illustrates how data flows through the entire pipeline — from dataset import to an interactive prediction system.

---

## 🚀 Step‑by‑Step Workflow

### 1️⃣ Data Loading & Inspection

* Loaded dataset with **Pandas**.
* Checked for **missing values** and **duplicate records**.

### 2️⃣ Exploratory Data Analysis (EDA)

* Plotted distribution of spam vs. ham.
* Measured message lengths.
* Created **word clouds** to visualize frequent words.

### 3️⃣ Text Preprocessing

* Converted all text to lowercase.
* Removed punctuation, URLs, and special characters.
* Used `TfidfVectorizer` to convert text into numerical features.

### 4️⃣ Model Building

* Train/test split: 80% training, 20% testing.
* Used **Logistic Regression** with class balancing.
* Achieved strong generalization on unseen data.

### 5️⃣ Model Evaluation

* Measured **Accuracy**, **Precision**, **Recall**, and **F1‑Score**.
* Generated and plotted **Confusion Matrix**.

### 6️⃣ Model Saving

* Saved trained model → `spam_model.pkl`
* Saved TF‑IDF vectorizer → `tfidf_vectorizer.pkl`

### 7️⃣ Gradio Interface

Developed a simple GUI using Gradio for interactive spam detection:

```python
import gradio as gr

iface = gr.Interface(fn=predict_message, inputs="text", outputs="text", title="Email Spam Detector")
iface.launch()
```

When run, it opens a browser window for instant predictions.   

---
Email Spam Detection Workflow Diagram   
---
```mermaid
📥  Email Spam Detection Workflow  
───────────────────────────────────────      
│  
├── 🧹 Data Preprocessing    
│     ├── Lowercasing   
│     ├── Remove URLs & Punctuation    
│     └── Stopword Removal   
│   
├── 🔠 Feature Extraction    
│     └── TF-IDF Vectorization  
│    
├── 🤖 Model Training  
│     └── Logistic Regression Classifier  
│  
├── 📊 Evaluation  
│     ├── Accuracy  
│     ├── Precision / Recall / F1  
│     └── Confusion Matrix  
│  
├── 💾 Model Saving  
│     ├── spam_model.pkl  
│     └── tfidf_vectorizer.pkl  
│  
└── 🖥️ Real-Time Prediction   
└── Gradio Web Interface 
```
---
 ## How to Run (Quick Start)   

### 1️⃣ Run the Notebook (Recommended)

Open the notebook Email_detection_codeFile.ipynb in JupyterLab or Jupyter Notebook and run all cells from top to bottom.
This will reproduce the full workflow including:

* Exploratory Data Analysis (EDA)

* Text preprocessing

* Model training and evaluation

* Saving trained artifacts (.pkl files)

### 2️⃣ Use Exported Artifacts (Fast Mode)

If the files tfidf_vectorizer.pkl and spam_model.pkl already exist in your directory, you can skip training and directly run predictions.

**Example script to predict a single email:**
```mermaid

import joblib   
import pandas as pd


vectorizer = joblib.load('tfidf_vectorizer.pkl')  
model = joblib.load('spam_model.pkl')

texts = ["Congratulations — you have won a prize! Click here to claim."]


X = vectorizer.transform(texts)   
pred = model.predict(X)

print(pred)  # Output: ['spam'] or ['ham']
```
### 3️⃣ Run Gradio Demo (Optional Interactive App)

If your notebook includes a Gradio interface, look for a cell that launches it, for example:

demo.launch(share=False)


Run that cell to open the local Gradio app.

A link (e.g., http://127.0.0.1:7860) will appear in the notebook output.

Open the link in your browser to test the spam detector interactively.

Set share=True to generate a public link for sharing your demo.

---
    
## ⚙️ Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/your‑username/spam‑detection.git
cd spam‑detection
```

### Install Dependencies

```bash
pip install pandas numpy seaborn matplotlib wordcloud scikit‑learn joblib gradio
```

### Run the Notebook or Python File

```bash
python spam_detector.py
```

### Launch Gradio Interface

A local URL will appear in your terminal — open it to test the model.

---

## 🧪 Example Output

**Input Message:**

> Congratulations! You’ve won a free gift card. Click the link to claim now!

**Output Prediction:**

```
Prediction: Spam
Spam Probability: 0.97
```

---

## 📊 Results Summary   

| **Metric**              | **Value**        |
|--------------------------|---------------------------|
| **Model**                | Logistic Regression       |
| **Feature Extraction**   | TF-IDF                    |
| **Accuracy**             | **0.98 (98%)**            |
| **Precision (Spam)**     | 0.94                      |
| **Recall (Spam)**        | 0.89                      |
| **F1-Score (Spam)**      | 0.91                      |
| **Precision (Ham)**      | 0.98                      |
| **Recall (Ham)**         | 0.99                      |
| **F1-Score (Ham)**       | 0.99                      |
| **Macro Average F1**     | 0.95                      |
| **Weighted Average F1**  | 0.98                      |
| **Support (Total)**      | 1,115 messages            |



---
## 📈 Confusion Matrix Diagram




| **Actual↓ / Predicted→** | **Spam** | **Ham** |
|------------------------:|:--------:|:-------:|
| **Spam**                | 958       | 8       |
| **Ham**                 | 17        | 132      |

**Accuracy:** ≈ 98%  
**Precision / Recall / F1:** Evaluated using `classification_report` from scikit-learn



---

## 📁 Project Structure

```
📦 Spam Detection Project
├── data/
│   └── spam.csv
├── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
├── notebook/
│   └── spam_detection.ipynb
├── spam_detector.py
├── README.md
└── requirements.txt
```

---

## 🧭 Future Improvements

* Integrate **deep learning** models (e.g., LSTM, BERT).
* Perform **dataset balancing** and **hyperparameter tuning**.
* Deploy the model via **Flask**, **Streamlit**, or **Docker**.
* Add a **REST API endpoint** for external usage.

---

## 👨‍💻 Author

**Ali Raza**
BS IT Student | Data Science & AI Enthusiast
📧 [your‑[email@example.com](mailto:email@example.com)]
🌐 [LinkedIn / GitHub Profile Link]

---

## 📜 License

This project is open‑source under the **MIT License**.

---

⭐ *If you like this project, don’t forget to star it on GitHub!*
