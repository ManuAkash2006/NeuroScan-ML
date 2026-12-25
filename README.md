# 🧠 NeuroScan – EEG Seizure Detection & Migraine Classification

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-02569B?style=for-the-badge)

## 📌 Project Overview

NeuroScan is a machine learning-based neurological analysis project that explores EEG seizure detection and migraine classification using signal processing, supervised learning and interactive data visualization.

The project consists of two independent implementations:

- An EEG seizure detection web application developed using Flask.
- A migraine classification model developed using Python and Google Colab.

The project demonstrates the application of machine learning techniques to neurological data analysis.

## 🎯 Project Objectives

- Analyze and preprocess EEG recordings.
- Extract statistical and spectral features from EEG signals.
- Explore seizure activity classification using Random Forest.
- Classify migraine types based on symptom-related features.
- Compare supervised machine learning algorithms.
- Visualize predictions and model insights through an interactive interface.

## 🔬 Module 1: EEG Seizure Detection

The EEG seizure detection module is a Flask-based web application that processes EEG recordings in European Data Format (.edf).

### Key Features

- EEG file upload with drag-and-drop support
- EEG signal preprocessing
- Butterworth bandpass filtering (0.5–40 Hz)
- Z-score normalization
- Five-second signal segmentation
- Statistical and spectral feature extraction
- Random Forest-based classification
- Abnormal signal segment identification
- EEG spike detection
- Frequency band visualization
- Feature importance analysis
- Interactive dashboard
- Session-based demo authentication

### EEG Frequency Bands

| Frequency Band | Frequency Range |
|----------------|-----------------|
| Delta | 0.5–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Gamma | Above 30 Hz |

### Feature Extraction

The EEG processing module extracts features such as:

- Mean
- Variance
- Signal energy
- Root Mean Square (RMS)
- Entropy
- Frequency band powers

These features are used as inputs to the Random Forest classifier.

### EEG Processing Workflow

```text
         EEG Recording (.edf)
                  |
                  v
         Signal Preprocessing
                  |
                  v
        Filtering & Normalization
                  |
                  v
          Signal Segmentation
                  |
                  v
          Feature Extraction
                  |
                  v
        Random Forest Classifier
                  |
                  v
         Classification Results
                  |
                  v
        Interactive Web Dashboard
```

### Model Training

The EEG classification module uses a Random Forest classifier trained on synthetic EEG-like signal windows.

The application supports EDF recordings such as those available through the CHB-MIT Scalp EEG Database.

The current implementation is an experimental baseline and has not been clinically validated using independent patient-level testing.

## 🧪 Module 2: Migraine Classification

The migraine classification module is implemented in a Google Colab notebook using supervised machine learning algorithms.

The model analyzes symptom-related features to classify different migraine types.

### Machine Learning Models

| Algorithm | Purpose |
|-----------|---------|
| Decision Tree | Classification using decision-based rules |
| Random Forest | Ensemble-based classification and feature importance analysis |

### Data Preprocessing

- Dataset loading using Pandas
- Missing-value handling using median imputation
- Target label encoding
- Feature standardization using StandardScaler
- Stratified training and testing split

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Training data | 80% |
| Testing data | 20% |
| Random state | 42 |
| Random Forest estimators | 100 |
| Classification type | Multiclass classification |

### Model Evaluation

The notebook evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report
- Feature importance

### Migraine Classification Workflow

```text
          Migraine Dataset
                  |
                  v
          Data Preprocessing
                  |
                  v
          Feature Standardization
                  |
                  v
           Train-Test Split
                  |
         +--------+--------+
         |                 |
         v                 v
    Decision Tree     Random Forest
         |                 |
         +--------+--------+
                  |
                  v
          Model Evaluation
                  |
                  v
       Migraine Type Classification
```

## 🏗️ Overall Project Architecture

```text
                 NeuroScan
                     |
          +----------+----------+
          |                     |
          v                     v
   EEG Seizure Detection   Migraine Classification
          |                     |
    Signal Processing       Data Preprocessing
          |                     |
    Feature Extraction      Feature Scaling
          |                     |
    Random Forest          Decision Tree / RF
          |                     |
    Flask Dashboard         Colab Notebook
          |                     |
    EEG Analysis            Model Evaluation
```

Both modules are independent implementations within the same project repository.

## 🛠️ Technology Stack

| Category | Technologies |
|----------|-------------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Algorithms | Random Forest, Decision Tree |
| Data Processing | Pandas, NumPy |
| Signal Processing | SciPy, MNE, pyEDFlib |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Matplotlib, Seaborn, Chart.js |
| Development Environment | Google Colab |
| EEG File Format | EDF |
| Migraine Dataset Format | CSV |

## 📂 Project Structure

```text
NeuroScan-ML/
|
|-- flask_app/
|   |-- app.py
|   |
|   |-- modules/
|   |   |-- eeg_processing.py
|   |   |-- features.py
|   |   |-- model.py
|   |   |-- spike_detection.py
|   |
|   |-- templates/
|   |-- static/
|   |-- uploads/
|
|-- Migraine Classification Notebook (.ipynb)
|-- pyproject.toml
|-- README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.11 or a compatible newer version
- pip
- Git
- Google Colab for notebook execution

### 1. Install Dependencies

```bash
pip install flask numpy scipy scikit-learn mne pyedflib pandas matplotlib seaborn
```

### 2. Run the EEG Web Application

Open a terminal in the project directory.

```bash
cd flask_app
python app.py
```

Open the following address in your browser:

```text
http://localhost:5000
```

The application trains its demonstration classifier during startup.

Use the application's local demo login and upload a suitable EDF recording to explore the signal analysis dashboard.

### 3. Run the Migraine Classification Notebook

1. Open Google Colab.
2. Upload the migraine classification notebook from this repository.
3. Upload the required migraine symptom classification CSV dataset.
4. Update the dataset filename in the notebook if necessary.
5. Execute the notebook cells sequentially.
6. Review the classification results and visualizations.

## 📊 Dataset Information

### EEG Dataset

The application supports EEG recordings from the CHB-MIT Scalp EEG Database.

Dataset reference:

[CHB-MIT Scalp EEG Database – PhysioNet](https://physionet.org/content/chbmit/1.0.0/)

The current EEG classifier is trained using synthetic EEG-like data rather than a validated clinical training pipeline.

### Migraine Dataset

The migraine classification notebook requires a CSV dataset containing symptom-related features and migraine type labels.

The original dataset must be supplied separately to reproduce the notebook experiments.

## 📈 Visualizations

The project includes visualization techniques such as:

- EEG waveform visualization
- Frequency band power charts
- EEG spike markers
- Classification probability visualization
- Confusion matrix heatmaps
- Migraine class distribution
- Age distribution analysis
- Random Forest feature importance

## 🌍 Potential Applications

- Biomedical signal processing research
- Neurological data analysis
- EEG signal classification experiments
- Healthcare-oriented machine learning research
- Educational decision-support prototypes

## 🔮 Future Enhancements

- Training on labeled clinical EEG datasets
- Patient-independent model validation
- Deep learning-based EEG classification
- Improved migraine classification evaluation
- Real-time EEG monitoring
- Integration of both modules into a unified dashboard
- Improved authentication and application security

## 📚 Learning Outcomes

This project demonstrates practical experience in:

- Supervised machine learning
- Biomedical signal processing
- Statistical and spectral feature extraction
- Multiclass classification
- Model evaluation and comparison
- Data visualization
- Flask web application development
- Machine learning model integration

## 👨‍💻 Author

**Pulikonda Manu Akash**

GitHub: [ManuAkash2006](https://github.com/ManuAkash2006)

## ⚠️ Disclaimer

NeuroScan is an educational and experimental machine learning project.

It is not a clinically validated medical device and must not be used for medical diagnosis, treatment decisions or emergency seizure monitoring.

## 📌 Project Status

Academic machine learning and biomedical signal processing prototype.
