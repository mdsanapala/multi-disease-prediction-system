🩺 Multi-Disease Prediction System (ML + SHAP + Offline Support)

An end-to-end Machine Learning–based healthcare decision support system that predicts multiple diseases using patient clinical and lab data.
The system is designed to work offline, provide explainable AI (SHAP) outputs, and is future-ready for hardware (Raspberry Pi) and hospital system integration.

🚀 Diseases Covered

The system currently supports prediction for:

Disease	Model Accuracy (Approx.)
Diabetes	~75%
Heart Disease	~85%
Kidney Disease (CKD)	~99%
Liver Disease	~75%
Thyroid Disease	~99%
Anemia	~100%
Blood Transfusion Need	~77%
🧠 Key Features

✅ Multi-disease prediction using XGBoost

✅ Works offline (no internet required after setup)

✅ Explainable AI using SHAP (global & individual explanations)

✅ Separate training pipelines for each disease

✅ Modular & scalable architecture

✅ Ready for Raspberry Pi / Edge deployment

✅ Can be integrated with Hospital Management Systems (HMS)

🏗️ Project Architecture (High Level)
Patient Data / Lab Reports
        ↓
Preprocessing & Scaling
        ↓
Disease-Specific ML Models
        ↓
Prediction + Probability
        ↓
SHAP Explainability
        ↓
Offline Device / Hospital System Output

📁 Project Structure
multi-disease-prediction-system/
│
├── data/                # Datasets

├── models/              # Trained ML models (.pkl)

├── scalers/             # Feature scalers

├── src/
│   ├── train/           # Training scripts
│   ├── explain/         # SHAP explanation scripts
│   └── predict.py       # Unified prediction script

├── requirements.txt

└── README.md

⚙️ Tech Stack

Language: Python

ML Models: XGBoost

Explainability: SHAP

Libraries: scikit-learn, pandas, numpy, matplotlib

Deployment Ready: Raspberry Pi, Edge devices

Future Integration: Hospital Management Systems (HMS)

▶️ How to Run

1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Train models
python src/train/train_diabetes.py
python src/train/train_heart.py
# (similarly for other diseases)

3️⃣ Run prediction
python src/predict.py

4️⃣ Run SHAP explanations
python src/explain/shap_diabetes.py

🔍 Explainable AI (SHAP)

Global feature importance (which factors matter most)

Individual patient-level explanations

Improves trust, transparency, and clinical usability

🧩 Future Scope

🔌 Raspberry Pi–based offline medical device

🏥 Integration with hospital lab report systems

📄 Automatic printing of predictions with lab reports

🌐 Web & mobile interfaces

🔐 Patient data security & compliance

👨‍💻 Author

Murali Dharan Sanapala
B.Tech CSE | AI & ML Enthusiast
GitHub: https://github.com/mdsanapala

