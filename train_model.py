# train_model.py (update)
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load data
df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

# Pilih fitur & drop NA
df = df[["Survived", "Pclass", "Sex", "Age", "Fare", "SibSp"]].dropna()

# Encode gender
df["Sex"] = LabelEncoder().fit_transform(df["Sex"])

# Fitur dan target
X = df[["Pclass", "Sex", "Age", "Fare", "SibSp"]]
y = df["Survived"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Simpan model
joblib.dump(model, "titanic_model.pkl")
print("Model saved!")
