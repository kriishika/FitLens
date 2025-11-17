# Early Detection and Prevention of Obesity: BC2406 Analytics I Group Project

## Project Overview

This project applies data analytics to identify key lifestyle, dietary, and demographic factors influencing obesity risk, leveraging predictive modelling and visualization to enable targeted, actionable preventive health strategies in alignment with Singapore's HealthierSG initiative. Our solution, FitLens, translates machine learning insights into personalized digital recommendations.

## Table of Contents

- Executive Summary
- Business Problem
- Dataset & Variables
- Methodology
  - Exploratory Data Analysis
  - Predictive Modelling (Logistic Regression, CART, Random Forest)
  - Model Comparison
- FitLens Application Concept
- Results
- Installation & Usage Instructions
- Team
- References

---

## Executive Summary

Obesity is a rising challenge in Singapore, with existing interventions lacking personalization. Our work uses real-world data and machine learning to discover, model, and visualize obesity risk factors, advancing preventive care through customized recommendations for individuals and strategic guidance for policymakers.

## Business Problem

Despite HealthierSG's proactive campaigns, obesity rates continue to rise. This project demonstrates how analytics and machine learning can uncover actionable insights for effective, population-targeted prevention.

## Dataset

- Sourced from a Kaggle survey dataset (Turkey, 1610 samples, 14 variables, obesity class)
- Features: age, sex, family obesity history, fast food and vegetable consumption, meal frequency, snacking, smoking, exercise frequency, screen time, transportation mode, and more
- No missing values or outliers present in the data

## Methodology

### Exploratory Data Analysis
- Bivariate and multivariate analyses reveal complex relationship between age, diet, exercise, genetics, transportation, and obesity risk.

### Predictive Modeling
- **Logistic Regression:** Strong overall accuracy (84.1%), high interpretability for general risk factors. Key predictors include age, vegetable intake, fast food/snacking, exercise frequency, family obesity history, screen time.
- **CART:** Decision tree model with best accuracy (87.99%), recommended for policy implementation due to transparency and strong segmenting ability. Splits mainly on age, dietary pattern, and exercise, making it suitable for HealthierSG's preventive vision.
- **Random Forest:** Ensemble model, robust accuracy (85.5%), ideal for backend risk assessment but less interpretable. Highest impact variables: age, meal number, vegetable intake.

### Model Comparison

| Model             | Accuracy | Strengths                       | Limitations                            | Use Case                |
|-------------------|----------|--------------------------------|---------------------------------------|-------------------------|
| Logistic Regression| 84.1%    | Coefficient interpretation     | Linear assumptions, less multifactorial | Policy, education       |
| CART              | 87.99%   | Easy to visualize, actionable  | Needs pruning, can overfit             | Health app, preventive  |
| Random Forest     | 85.5%    | Robust, variable importance    | Less transparent                      | Backend, research       |

## FitLens Digital Companion App

- **Concept:** Integrates CART model for personalized recommendations to reduce obesity risk
- **Features:** Behavioral nudges, real-time tracking, adaptive guidance, stakeholder engagement, and data-driven insights
- **Implementation Plan:** Pilot testing, stakeholder training, staged rollout, and continuous improvement

## Installation & Usage

- Data Source: Kaggle obesity survey dataset (provide link if applicable)
- Code: R scripts for EDA, model training (Logistic Regression, CART, Random Forest), and FitLens prototype
- Instructions: Clone repo, run R scripts in provided order, review results and FitLens mockup


## References

Reports, academic journals, Singapore MOH datasets, official HealthierSG media, Kaggle data sources, and cited medical literature.
