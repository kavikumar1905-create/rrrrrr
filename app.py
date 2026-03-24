from flask import Flask, request, render_template
import numpy as np
import pickle
import pandas as pd
import sqlite3
import os
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from flask import request, redirect, url_for


# ================= FLASK =================

app = Flask(__name__)

DATABASE = "anemia.db"


# ================= DATABASE CONNECTION =================

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


# ================= CREATE DATABASE =================

def init_db():

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS anemia_history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age INTEGER,
        gender TEXT,
        hb REAL,
        mch REAL,
        mchc REAL,
        mcv REAL,
        predicted_level TEXT,
        test_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


init_db()


@app.route('/book_appointment', methods=['POST'])
def book_appointment():
    name = request.form['name']
    email = request.form['email']
    phone = request.form['phone']
    date = request.form['date']
    time = request.form['time']

    conn = sqlite3.connect("anemia.db")
    cursor = conn.cursor()

    cursor.execute("INSERT INTO appointments (name,email,phone,date,time) VALUES (?,?,?,?,?)",
                   (name, email, phone, date, time))

    conn.commit()
    conn.close()

    return redirect(url_for('appointment_success'))


# ================= LOAD MODELS =================

rf_model = pickle.load(open("model/random_forest_model.pkl","rb"))
lr_model = pickle.load(open("model/logistic_model.pkl","rb"))
svm_model = pickle.load(open("model/svm_model.pkl","rb"))
scaler = pickle.load(open("model/scaler.pkl","rb"))


# ================= LOAD DATASET =================

df = pd.read_csv("dataset/anemia.csv")

X = df.drop("Anemia_Level", axis=1)
y = df["Anemia_Level"]


# ================= TRAIN TEST SPLIT =================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
X_test_scaled = scaler.transform(X_test)


# ================= MODEL EVALUATION =================

rf_pred = rf_model.predict(X_test_scaled)
lr_pred = lr_model.predict(X_test_scaled)
svm_pred = svm_model.predict(X_test_scaled)

rf_accuracy = round(accuracy_score(y_test,rf_pred)*100,2)
rf_precision = round(precision_score(y_test,rf_pred,average="weighted")*100,2)
rf_recall = round(recall_score(y_test,rf_pred,average="weighted")*100,2)
rf_f1 = round(f1_score(y_test,rf_pred,average="weighted")*100,2)

lr_accuracy = round(accuracy_score(y_test,lr_pred)*100,2)
lr_precision = round(precision_score(y_test,lr_pred,average="weighted")*100,2)
lr_recall = round(recall_score(y_test,lr_pred,average="weighted")*100,2)
lr_f1 = round(f1_score(y_test,lr_pred,average="weighted")*100,2)

svm_accuracy = round(accuracy_score(y_test,svm_pred)*100,2)
svm_precision = round(precision_score(y_test,svm_pred,average="weighted")*100,2)
svm_recall = round(recall_score(y_test,svm_pred,average="weighted")*100,2)
svm_f1 = round(f1_score(y_test,svm_pred,average="weighted")*100,2)


# ================= BEST MODEL =================

accuracies = {
    "Random Forest": rf_accuracy,
    "Logistic Regression": lr_accuracy,
    "SVM": svm_accuracy
}

best_algorithm = max(accuracies, key=accuracies.get)


# ================= ROUTES =================

@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/home")
def home():
    return render_template("index.html")


# ================= PREDICTION =================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        name = request.form["name"]
        age = int(request.form["age"])

        gender_val = request.form["gender"]

        if gender_val == "0":
            gender = "Male"
            gender_num = 0
        else:
            gender = "Female"
            gender_num = 1

        hb = float(request.form["hb"])
        mch = float(request.form["mch"])
        mchc = float(request.form["mchc"])
        mcv = float(request.form["mcv"])

    except:
        return "Invalid Input"


    algorithm = request.form["algorithm"]

    data = pd.DataFrame(
        [[gender_num, hb, mch, mchc, mcv]],
        columns=["Gender","Hemoglobin","MCH","MCHC","MCV"]
    )

    data = scaler.transform(data)

    if algorithm == "rf":
        model = rf_model
    elif algorithm == "lr":
        model = lr_model
    else:
        model = svm_model

    prediction = model.predict(data)[0]


    # ================= SAVE TO DATABASE =================

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO anemia_history
    (name,age,gender,hb,mch,mchc,mcv,predicted_level)
    VALUES (?,?,?,?,?,?,?,?)
    """,(name,age,gender,hb,mch,mchc,mcv,prediction))

    conn.commit()
    conn.close()


    return render_template("result.html",prediction=prediction)


# ================= ACCURACY PAGE =================


@app.route("/accuracy")
def accuracy():

    try:
        accuracy_data = {
            "Random Forest": rf_accuracy,
            "Logistic Regression": lr_accuracy,
            "Support Vector Machine": svm_accuracy
        }

        # ✅ REMOVE NONE VALUES (safety)
        accuracy_data = {k: v for k, v in accuracy_data.items() if v is not None}

        # ✅ CHECK EMPTY
        if not accuracy_data:
            return render_template(
                "accuracy.html",
                accuracy={},
                best_model=None
            )

        best_model = max(accuracy_data, key=accuracy_data.get)

        return render_template(
            "accuracy.html",
            accuracy=accuracy_data,
            best_model=best_model
        )

    except Exception as e:
        print("ERROR:", e)
        return render_template(
            "accuracy.html",
            accuracy={},
            best_model=None
        )

# ================= CONSULTATION =================

@app.route('/consultation')
def consultation():
    return render_template('consultation.html')


@app.route('/appointment_success')
def appointment_success():
    return render_template('appointment_success.html')

@app.route('/appointments')
def appointments():
    conn = sqlite3.connect("anemia.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM appointments")
    data = cursor.fetchall()

    conn.close()

    return render_template('appointments.html', data=data)


# ================= HISTORY =================

@app.route("/history")
def history():

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM anemia_history ORDER BY test_date DESC")

    history = cursor.fetchall()

    conn.close()

    return render_template("history.html",history=history)


# ================= RUN =================


@app.route("/about")
def about():
    return render_template("about.html")


# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True)