# Wine Quality Predictive Modeling: A Random Forest Classifier

## Objective
This project implements a machine learning pipeline to classify wine quality based on physicochemical tests. The primary objective is to discretize continuous quality scores into a 4-tier categorical system (Poor, Average, Good, Excellent) and construct an optimized Random Forest model capable of detecting minority classes in a severely imbalanced feature space.

## Dataset Description
The data is sourced from the [Wine Quality Dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset) via Kaggle. 

**Target Discretization Logic:**
* `Poor`: Quality $\le 4$
* `Average`: Quality $5$ to $6$ (Majority Class: ~82%)
* `Good`: Quality $= 7$
* `Excellent`: Quality $\ge 8$ (Minority Class: ~1.4%)

## Project Architecture & Pipeline

The pipeline addresses two fundamental data flaws: severe class imbalance and multicollinearity.

### 1. Data Ingestion & Discretization
* Automates retrieval using the `kagglehub` API.
* Maps the target variable to the 4-tier categorical structure.

### 2. Target Balancing (SMOTE)
To resolve the Accuracy Paradox (where the model achieved 92% global accuracy by blindly predicting "Average" and failing to detect "Poor" or "Excellent" wines), the pipeline injects **SMOTE** (Synthetic Minority Over-sampling Technique).
* Generates synthetic physicochemical profiles for the minority classes using $k$-Nearest Neighbors interpolation.

## Installation & Prerequisites

Ensure the following Python libraries are installed in your environment:

```bash
pip install pandas numpy scikit-learn imbalanced-learn kagglehub
```

## Execution

Run the primary pipeline 

```bash
python wine_classifier.py
```