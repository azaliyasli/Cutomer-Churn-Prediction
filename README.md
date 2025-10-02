# 🤖 Customer Churn Prediction with ANN

## 📌 Overview
This project demonstrates how to build and train an **Artificial Neural Network (ANN)** using **TensorFlow/Keras** to predict **customer churn** (whether a customer will leave the bank or not).  

The model is trained on the **Churn_Modelling dataset**, which contains customer information such as credit score, geography, gender, age, balance, and activity details.

---

## ✨ Features
- Load and preprocess the dataset  
- Encode categorical features:
  - `Gender` → Label Encoding  
  - `Geography` → One-Hot Encoding  
- Apply feature scaling with `StandardScaler`  
- Build an ANN with:
  - 2 hidden layers (ReLU activation)  
  - 1 output layer (Sigmoid activation for binary classification)  
- Compile using:
  - Optimizer: **Adam**  
  - Loss: **Binary Crossentropy**  
  - Metric: **Binary Accuracy**  
- Train with batch size = 32, epochs = 100  
- Evaluate with:
  - Confusion Matrix  
  - Accuracy Score  

---

## 📂 Dataset
The `Churn_Modelling.csv` file includes:  
- **Features**: Credit Score, Geography, Gender, Age, Tenure, Balance, Products, Credit Card, Active Member, Estimated Salary  
- **Target**: `Exited` (0 = Stayed, 1 = Churned)

---

## 🛠 Requirements
- Python 3.x  
- pandas  
- numpy  
- scikit-learn  
- tensorflow  
