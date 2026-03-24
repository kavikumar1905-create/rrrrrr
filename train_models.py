import pandas as pd
import numpy as np
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

try:

    os.makedirs("model", exist_ok=True)

    # Load dataset
    df = pd.read_csv("dataset/anemia.csv")

    print("Dataset Loaded")
    print(df.head())

    # Features & Target
    X = df.drop("Anemia_Level", axis=1)
    y = df["Anemia_Level"]

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Train Test Split Done")

    # Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Scaling Done")

    # Models
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    lr = LogisticRegression(max_iter=5000)
    svm = SVC(kernel='rbf', probability=True)

    print("Training Models...")

    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    svm.fit(X_train, y_train)

    print("Training Completed")

    # Predictions
    rf_pred = rf.predict(X_test)
    lr_pred = lr.predict(X_test)
    svm_pred = svm.predict(X_test)

    # ================= ACCURACY =================
    rf_acc = accuracy_score(y_test, rf_pred)
    lr_acc = accuracy_score(y_test, lr_pred)
    svm_acc = accuracy_score(y_test, svm_pred)

    print("\n===== MODEL ACCURACY =====")

    print("Random Forest :", rf_acc)
    print("Logistic Regression :", lr_acc)
    print("SVM :", svm_acc)

    # Save accuracy for flask
    accuracy_data = {
        "rf": round(rf_acc * 100, 2),
        "lr": round(lr_acc * 100, 2),
        "svm": round(svm_acc * 100, 2)
    }

    pickle.dump(accuracy_data, open("model/accuracy.pkl", "wb"))

    # ================= METRICS =================

    print("\n===== RANDOM FOREST METRICS =====")

    rf_precision = precision_score(y_test, rf_pred, average='weighted')
    rf_recall = recall_score(y_test, rf_pred, average='weighted')
    rf_f1 = f1_score(y_test, rf_pred, average='weighted')

    print("Accuracy :", rf_acc)
    print("Precision :", rf_precision)
    print("Recall :", rf_recall)
    print("F1 Score :", rf_f1)

    print("\n===== LOGISTIC REGRESSION METRICS =====")

    lr_precision = precision_score(y_test, lr_pred, average='weighted')
    lr_recall = recall_score(y_test, lr_pred, average='weighted')
    lr_f1 = f1_score(y_test, lr_pred, average='weighted')

    print("Accuracy :", lr_acc)
    print("Precision :", lr_precision)
    print("Recall :", lr_recall)
    print("F1 Score :", lr_f1)

    print("\n===== SVM METRICS =====")

    svm_precision = precision_score(y_test, svm_pred, average='weighted')
    svm_recall = recall_score(y_test, svm_pred, average='weighted')
    svm_f1 = f1_score(y_test, svm_pred, average='weighted')

    print("Accuracy :", svm_acc)
    print("Precision :", svm_precision)
    print("Recall :", svm_recall)
    print("F1 Score :", svm_f1)

    # ================= CONFUSION MATRIX =================
    print("\nConfusion Matrix (Random Forest)")
    print(confusion_matrix(y_test, rf_pred))

    # ================= CLASSIFICATION REPORT =================
    print("\nClassification Report")
    print(classification_report(y_test, rf_pred))

    # ================= SAVE MODELS =================
    pickle.dump(rf, open("model/random_forest_model.pkl", "wb"))
    pickle.dump(lr, open("model/logistic_model.pkl", "wb"))
    pickle.dump(svm, open("model/svm_model.pkl", "wb"))
    pickle.dump(scaler, open("model/scaler.pkl", "wb"))

    print("\nModels Saved Successfully")

except Exception as e:
    print("Error :", e)