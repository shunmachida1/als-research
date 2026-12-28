# Cross-Dataset Generalization in Machine Learning-Based ALS Speech Classification

**Research Project | Machine Learning | Speech Processing | Biomedical AI**

## Overview

This project investigates whether combining Wavelet Packet Decomposition (WPD) and eGeMAPS acoustic features improves cross-dataset generalization in machine-learning-based Amyotrophic Lateral Sclerosis (ALS) speech classification.

Speech characteristics can change as ALS affects the muscles responsible for speech production. Machine learning offers a potential approach to identifying acoustic patterns associated with these changes. However, models trained on one dataset may struggle when evaluated on independently collected recordings due to differences in recording conditions, microphones, and dataset characteristics.

This research evaluates three feature representations across multiple classification algorithms using internal validation and independent external validation.

## Research Question

Does combining Wavelet Packet Decomposition and eGeMAPS features improve cross-dataset generalization compared to using either feature representation independently?

### Hypothesis

Combining WPD and eGeMAPS features will improve classification performance and cross-dataset generalization compared to either feature representation individually.

The experimental results did not consistently support this hypothesis.

## Methodology

### 1. Datasets

Two independently collected speech datasets were used:

- **Minsk2020 ALS Database:** Used for model development and internal validation.
- **VOC-ALS:** Used for independent external validation.

The datasets contain speech recordings from individuals with ALS and healthy controls.

Recordings were processed and organized at the participant level to produce individual feature vectors.

### 2. Audio Preprocessing

Audio recordings underwent preprocessing before feature extraction, including:

- Resampling to 16 kHz.
- Conversion to mono audio.
- Removal of the DC offset.
- Audio segmentation where applicable.

### 3. Feature Extraction

Two acoustic feature representations were investigated.

**Wavelet Packet Decomposition (WPD)**

WPD decomposes audio signals into frequency subbands, allowing the extraction of features representing the distribution of signal energy across different frequency regions.

Implementation:
- Wavelet: Daubechies 4 (`db4`)
- Decomposition level: 5
- Boundary mode: Symmetric
- Frequency-ordered decomposition nodes
- Normalized subband energy features

**eGeMAPS**

The extended Geneva Minimalistic Acoustic Parameter Set (eGeMAPS) provides standardized acoustic features commonly used in speech and voice analysis.

Features were extracted using the openSMILE toolkit.

**Combined Features**

The two representations were concatenated into a single feature vector to investigate whether their complementary information improved classification performance, merged by participant_id and diagnosis into a CSV file. 

### 4. Classification

Three classification approaches were investigated:

- Support Vector Machines (SVC)
- Logistic Regression
- Linear Discriminant Analysis (LDA)

Feature scaling and hyperparameter optimization were also evaluated.

Used GridSearchCV exploring different regularization and kernel parameters.

### 5. Evaluation

Models were evaluated using internal and external validation.

**Internal Validation**

Models were evaluated using the Minsk2020 dataset.

**External Validation**

Trained models were evaluated on VOC-ALS to investigate whether their learned patterns generalized to an independently collected dataset.

Evaluation metrics included:

- Accuracy
- F1-score
- Sensitivity (Recall)
- Specificity
- ROC-AUC

ROC-AUC was used as the primary evaluation metric.

## Results

### Internal Validation

Selected results from the experiments:

| Classifier | Features | ROC-AUC |
|---|---|---:|
| SVC (optimized) | Combined | 0.831 |
| SVC (optimized) | eGeMAPS | 0.793 |
| SVC (optimized) | WPD | 0.756 |
| Logistic Regression (optimized) | eGeMAPS | 0.840 |
| Logistic Regression (optimized) | WPD | 0.726 |
| Logistic Regression (optimized) | Combined | 0.795 |
| LDA | eGeMAPS | 0.832 |
| LDA | WPD | 0.723 |
| LDA | Combined | 0.786 |

### External Validation

Selected external validation results:

| Classifier | Features | ROC-AUC |
|---|---|---:|
| SVC | WPD | 0.581 |
| SVC | eGeMAPS | 0.656 |
| SVC | Combined | 0.584 |
| Logistic Regression | WPD | 0.522 |
| Logistic Regression | eGeMAPS | 0.726 |
| Logistic Regression | Combined | 0.523 |
| LDA | WPD | 0.566 |
| LDA | eGeMAPS | 0.554 |
| LDA | Combined | 0.541 |

*Note: These results come from separate experimental runs and should not be interpreted as a single controlled comparison of all classifiers.*

### Key Findings

1. Combining WPD and eGeMAPS did not consistently improve classification performance.
2. eGeMAPS generally performed better than WPD in the evaluated experiments.
3. Stronger internal validation performance did not necessarily translate into stronger external validation performance.
4. Performance varied considerably between classifiers and datasets.

Overall, the experimental results did not support the original hypothesis.

## Limitations

Several limitations should be considered:

- **Dataset size:** The available datasets contain relatively few participants, limiting the amount of data available for model development.
- **Dataset differences:** Differences in recording environments, microphones, and collection protocols may affect feature distributions.
- **Generalization:** Performance on one external dataset does not establish generalization across all ALS speech datasets.
- **Model variability:** Results varied across classification algorithms and experimental configurations.
- **Clinical applicability:** These models are research experiments and are not validated diagnostic tools.

## Project Structure

```text
als-research/
│
├── data/
│   ├── raw/
│   │   ├── minsk/
│   │   └── voc_als/
│   │
│   └── processed/
│       ├── minsk/
│       └── voc/
│
├── models/
│   ├── svc/
│   ├── logistic_regression/
│   └── lda/
│
├── src/
│   ├── external_val/
│   ├── extraction/
│   ├── utils/
│   ├── test/
│   └── train/
│
├── training_logs.txt
├── requirements.txt
│
└── README.md
```

*Directory structure is illustrative; adjust it to match the final repository.*

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- PyWavelets
- openSMILE
- SciPy
- SoundFile
- Matplotlib
- Joblib

## Reproducibility

The project uses Python-based preprocessing, feature extraction, and machine-learning workflows.

Experimental configurations, evaluation metrics, and model results are documented in the project's training logs.

To reproduce the experiments, the original datasets and required Python dependencies must be obtained and configured locally.

## Conclusion

This research investigated whether combining two acoustic feature representations could improve the cross-dataset generalization of machine-learning-based ALS speech classification.

Although combined features sometimes improved internal validation results, they did not consistently outperform individual feature representations during external validation.

The findings highlight the importance of independent external validation when evaluating machine-learning models for biomedical speech classification.

The results also suggest that increasing feature complexity does not necessarily improve generalization across independently collected datasets.

---

**Disclaimer:** This project is for research and educational purposes only. It is not intended for clinical diagnosis, medical screening, or treatment decisions.# als-research
