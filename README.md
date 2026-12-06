# Fault Detection in Industrial Sensor Data Under Different Noise Levels

## Project Overview

This Machine Learning Concepts project investigates hydraulic pump fault detection under different Gaussian noise levels. Six classification models are trained on clean sensor features and evaluated on clean and noisy test data to compare their robustness.

## Dataset

- Source: [UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)
- Original cycles: 2,205
- Selected records: 2,000
- Sensor channels: 17
- Extracted features: 68 (mean, standard deviation, minimum and maximum)
- Normal (0): 1,107 records — no pump leakage
- Faulty (1): 893 records — weak or severe pump leakage
- Grouped training/testing split: 1,602 / 398 records

## Machine Learning Models

1. Logistic Regression
2. Linear Support Vector Machine (SVM)
3. Polynomial SVM (Degree 2)
4. Polynomial SVM (Degree 3)
5. Decision Tree
6. Random Forest

## Methodology

```mermaid
flowchart TD
 A[UCI Hydraulic Dataset] --> B[Feature Extraction and Binary Target]
 B --> C[Grouped Train-Test Split]
 C --> D[Fit StandardScaler on Training Data]
 D --> E[Clean Training Features]
 D --> F[Standardized Test Features]
 E --> G[Train Six ML Models]
 F --> H[Gaussian Noise: 0, 0.1, 0.2, 0.3]
 G --> I[Evaluate Models]
 H --> I
 I --> J[Metrics and Confusion Matrices]
 J --> K[Grouped Cross-Validation and Robustness Ranking]
```

Gaussian noise is added only to standardized test features. The training data and target labels remain unchanged. Five-fold grouped cross-validation repeats the experiment with fold-specific preprocessing.

## Technologies Used

Python 3.13, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib and VS Code.

## Project Structure

```text
industrial_fault_detection/
├── Code/
├── Dataset/
│   └── dataset.csv
├── Processed_Dataset/
├── Graphs/
├── Final_Graphs/
├── Results/
├── Saved_Models/
├── Project_Reports/
└── README.md
```

## Installation (Windows PowerShell)

Open the project folder in VS Code. Ensure `Dataset/dataset.csv` is the prepared 2,000-record hydraulic dataset used by the project, not the raw UCI archive or the old Kaggle dataset.

If the existing `.venv313` environment works, skip installation. Otherwise, with Python 3.13 installed, run:

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install --upgrade pip
.\.venv313\Scripts\python.exe -m pip install numpy==2.2.6 pandas==2.3.3 matplotlib seaborn scikit-learn joblib
```

These are the known NumPy and Pandas versions; other dependencies are not pinned to the original environment.

## Quick Live Demonstration

If the processed datasets already exist, run the following from the project root:

```powershell
.\.venv313\Scripts\python.exe Code\model_training.py
.\.venv313\Scripts\python.exe Code\final_analysis.py
.\.venv313\Scripts\python.exe Code\model_validation.py
explorer .\Final_Graphs
```

This trains and evaluates all six models, displays the robustness ranking, checks data separation and opens the previously generated graphs. To refresh graphs after retraining, use the graph commands below.

## Run the Complete Project

Execute each command in order and check for errors before continuing. Close any interactive plot windows to allow scripts to finish.

```powershell
.\.venv313\Scripts\python.exe Code\main.py
.\.venv313\Scripts\python.exe Code\feasibility_test.py
.\.venv313\Scripts\python.exe Code\target_preparation.py
.\.venv313\Scripts\python.exe Code\eda.py
.\.venv313\Scripts\python.exe Code\preprocessing.py
.\.venv313\Scripts\python.exe Code\noise_generation.py
.\.venv313\Scripts\python.exe Code\model_training.py
.\.venv313\Scripts\python.exe Code\confusion_matrix_graphs.py
.\.venv313\Scripts\python.exe Code\performance_comparison.py
.\.venv313\Scripts\python.exe Code\svm_comparison.py
.\.venv313\Scripts\python.exe Code\train_test_comparison.py
.\.venv313\Scripts\python.exe Code\final_analysis.py
.\.venv313\Scripts\python.exe Code\roc_auc_graph.py
.\.venv313\Scripts\python.exe Code\model_validation.py
.\.venv313\Scripts\python.exe Code\cross_validation.py
.\.venv313\Scripts\python.exe Code\noise_cross_validation.py
Copy-Item .\Graphs\01_class_distribution.png .\Final_Graphs\
```

## Graph Generation Commands

| Visualization | Command (after prerequisites are generated) |
|---|---|
| Class distribution | `.\.venv313\Scripts\python.exe Code\eda.py` |
| Gaussian noise simulation | `.\.venv313\Scripts\python.exe Code\noise_generation.py` |
| All 24 confusion matrices | `.\.venv313\Scripts\python.exe Code\confusion_matrix_graphs.py` |
| Accuracy, precision, recall and F1 | `.\.venv313\Scripts\python.exe Code\performance_comparison.py` |
| Linear vs polynomial SVM | `.\.venv313\Scripts\python.exe Code\svm_comparison.py` |
| Training vs testing accuracy | `.\.venv313\Scripts\python.exe Code\train_test_comparison.py` |
| ROC-AUC curves | `.\.venv313\Scripts\python.exe Code\roc_auc_graph.py` |
| Noise-based cross-validation | `.\.venv313\Scripts\python.exe Code\noise_cross_validation.py` |

Open output folders:

```powershell
explorer .\Final_Graphs
explorer .\Graphs
explorer .\Results
```

Open all six confusion-matrix images (four matrices per image):

```powershell
Get-ChildItem .\Final_Graphs\03_confusion_*.png | ForEach-Object { Invoke-Item $_.FullName }
```

## Experimental Results

### Test Accuracy (%) — Single Grouped Split

| Model | Noise 0.0 | Noise 0.1 | Noise 0.2 | Noise 0.3 |
|---|---:|---:|---:|---:|
| Logistic Regression | 100.00 | 98.24 | 95.48 | 90.20 |
| Linear SVM | 100.00 | 98.24 | 92.46 | 87.19 |
| Polynomial SVM (Degree 2) | 79.40 | 81.91 | 78.64 | 76.38 |
| Polynomial SVM (Degree 3) | 82.41 | 82.41 | 81.91 | 81.16 |
| Decision Tree | 100.00 | 93.97 | 83.42 | 77.64 |
| Random Forest | 100.00 | 97.49 | 87.94 | 80.65 |

### Five-Fold Grouped Cross-Validation — Average Across Nonzero Noise Levels (%)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 96.28 | 94.44 | 97.65 | 95.97 | 98.37 |
| Linear SVM | 95.05 | 92.01 | 97.95 | 94.78 | 98.38 |
| Random Forest | 91.94 | 87.74 | 96.49 | 91.74 | 97.50 |
| Decision Tree | 81.53 | 75.55 | 88.50 | 81.31 | 82.17 |
| Polynomial SVM (Degree 3) | 77.12 | 86.87 | 73.52 | 76.07 | 95.60 |
| Polynomial SVM (Degree 2) | 75.52 | 76.24 | 79.79 | 75.78 | 90.85 |

- Best clean-data model: Random Forest (99.90% mean grouped CV accuracy).
- Most robust model by average noisy CV F1-score: Logistic Regression (95.97%).
- Logistic Regression achieves 93.04% mean CV accuracy at noise level 0.3.
- Total noise-based CV evaluations: 6 models × 4 noise levels × 5 folds = 120.

## Conclusion

Logistic Regression provides the strongest overall classification performance under the tested Gaussian noise conditions, while Random Forest achieves the highest clean-data cross-validation accuracy. The findings apply to hydraulic pump leakage on the selected test-rig dataset; external equipment and other noise types have not been validated.

## GitHub Upload Notes

Include the Code folder and the prepared dataset (subject to its license), or provide instructions for obtaining and preparing it. Include the graphs and results if you want them available for demonstration without rerunning the experiments. Do not upload the local virtual environment. Add `.venv313/`, `__pycache__/` and `*.pyc` to `.gitignore`.

## Reference

UCI Machine Learning Repository, Condition Monitoring of Hydraulic Systems, dataset 447.
