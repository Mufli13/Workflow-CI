import pandas as pd

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_experiment("Student_Performance")

df = pd.read_csv("student_clean.csv")

X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

y = (y >= y.median()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Student_Performance")

mlflow.autolog()

with mlflow.start_run():

    model = RandomForestClassifier(
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    pred = model.predict(X_test)

    acc = accuracy_score(
        y_test,
        pred
    )

    print("Accuracy:", acc)