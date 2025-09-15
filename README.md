# DA5401 Assignment 4 – GMM-Based Synthetic Sampling for Imbalanced Data

## 
- Name - Anumita
- Roll number - BE22B004

---

## Overview
This project addresses the class imbalance problem in credit card fraud detection by using a Gaussian Mixture Model (GMM) to generate synthetic minority samples. The goal is to compare model performance before and after balancing the dataset using GMM-based oversampling and clustering-based undersampling (CBU).

The notebook includes:
- Exploratory data analysis  
- Baseline model training and evaluation  
- GMM fitting and synthetic data generation  
- Rebalancing using GMM + CBU  
- Comparative performance analysis with conclusions  

---

## Dataset
**Source:** [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- **Rows:** 284,807  
- **Fraud cases:** 492 (≈0.17%) → heavily imbalanced  
- **Features:** 30 numerical (V1–V28 are PCA-transformed), plus `Time` and `Amount`

---

## Project Workflow

### Part A: Baseline Model & Data Analysis
1. **Data Loading and EDA**  
   - Load `creditcard.csv`  
   - Visualize class distribution  
   - Discuss the degree of imbalance  

2. **Model Training**  
   - Train a Logistic Regression classifier on the imbalanced training data  

3. **Baseline Evaluation**  
   - Evaluate with Precision, Recall, and F1-score for the minority class  
   - Explain why accuracy is misleading for imbalanced datasets  

---

### Part B: GMM for Synthetic Sampling
1. **Theory**  
   - Explain the difference between GMM-based sampling and SMOTE  
   - Discuss why GMM can capture complex minority class distributions  

2. **Implementation**  
   - Fit GMM on the minority class data  
   - Determine optimal number of components using AIC or BIC  

3. **Synthetic Data Generation**  
   - Sample new points from the fitted GMM  
   - Combine synthetic samples with original training data  

4. **Rebalancing with CBU**  
   - Apply clustering-based undersampling on the majority class  
   - Combine with GMM-generated minority data to create a balanced training set  

---

### Part C: Performance Evaluation and Conclusion
1. **Model Training**  
   - Train Logistic Regression on the GMM-balanced dataset  
   - Evaluate performance on the original (imbalanced) test set  

2. **Comparative Analysis**  
   - Compare Precision, Recall, and F1-score with baseline results  
   - Present results in a summary table or bar chart  

3. **Final Recommendation**  
   - Discuss whether GMM-based oversampling improved detection  
   - Provide a theoretically justified conclusion  

---

## Dependencies
Install required libraries before running the notebook:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
