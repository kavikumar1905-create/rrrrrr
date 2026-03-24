import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pickle

# Load dataset
data = pd.read_csv("dataset/anemia.csv")

X = data.drop("Result", axis=1)
y = data["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train models
rf = RandomForestClassifier(n_estimators=100)
lr = LogisticRegression(max_iter=1000)
svm = SVC()

rf.fit(X_train, y_train)
lr.fit(X_train, y_train)
svm.fit(X_train, y_train)

# Save models
pickle.dump(rf, open("model/random_forest_model.pkl", "wb"))
pickle.dump(lr, open("model/logistic_model.pkl", "wb"))
pickle.dump(svm, open("model/svm_model.pkl", "wb"))

print("Models trained and saved successfully")
