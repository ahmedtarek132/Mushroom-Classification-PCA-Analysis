# Categorical vs. Numerical: A Study on PCA & Naive Bayes (From Scratch)

## 📌 Project Overview
This project provides a deep-dive analysis into machine learning classification and dimensionality reduction. The core objective is to compare how algorithms behave on **Categorical Data** (Mushroom Dataset) versus **Numerical Data** (Wine Dataset). 

A key highlight of this project is the **From-Scratch Implementation** of:
* **Categorical Naive Bayes** (with Laplace Smoothing).
* **Principal Component Analysis (PCA)** (using Power Iteration and Deflation).

## 🧪 Experiment 1: Categorical Data (Mushroom Dataset)
In this experiment, we prove why standard PCA is not suitable for categorical data.

### 1. Baseline Performance
Using our custom Naive Bayes on all 22 categorical features, we achieved a high accuracy of **94.7%**.
![Baseline Confusion Matrix](images/baseline.png)

### 2. The Impact of PCA vs. Feature Selection
We compared reducing dimensions using PCA versus Feature Selection (`SelectKBest`).
* **PCA Failure:** Reducing to 2 components caused a significant drop in accuracy because PCA distorts arbitrary categorical distances.
* **Feature Selection Success:** Reducing features from 22 to 11 using Chi-Square maintained the performance.

![Accuracy Comparison](images/Accuracy_Comparison.png)
*Figure: Comparison showing PCA's accuracy drop vs. Feature Selection stability.*

---

## 🍷 Experiment 2: Numerical Data (Wine Dataset)
To contrast the first experiment, we applied PCA to numerical data, where it excels.

### 1. PCA 2D Visualization
Unlike categorical data, PCA successfully clustered the three wine classes in a 2D space, capturing the maximum variance effectively.
![PCA 2D Projection](images/PCA_2D.png)

### 2. Explained Variance & Correlation
The heatmap shows the high correlation between numerical features, which justifies the use of PCA to merge redundant information.
![Correlation Heatmap](images/pca.png)

### 3. Final Accuracy on Numerical Data
The model maintained excellent performance even after dimensionality reduction, as shown in the confusion matrix below:
![Numerical Confusion Matrix](images/confusion_matrix.png)

---

## 💡 Key Scientific Conclusion
* **For Categorical Data:** Standard PCA is inappropriate. Since categories have no inherent mathematical distance, PCA treats arbitrary label integers as real distances, leading to data deformation. **Feature Selection** is the superior choice here.
* **For Numerical Data:** PCA is highly effective. It successfully reduces noise and redundancy while preserving the structure of the data for the classifier.

## 🛠️ Requirements & Usage
1. **Dependencies:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`.
2. **Run:** Open the `20230023_20230175.ipynb` notebook in Google Colab or Jupyter and run all cells.

---
*Developed as part of a Machine Learning research project to demonstrate the importance of data-type awareness in dimensionality reduction.*
