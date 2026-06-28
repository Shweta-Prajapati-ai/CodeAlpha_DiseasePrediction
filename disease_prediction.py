import pandas as pd

df = pd.read_csv("dataset/Training (1).csv")

print(df.head())# Dataset information

print("Shape of dataset:")
print(df.shape)


print("\nColumns:")
print(df.columns)


print("\nFirst 5 rows:")
print(df.head())

# Check missing values

print("Missing Values:")
print(df.isnull().sum())


# Check disease column values

print("\nDisease Names:")
print(df['prognosis'].unique())

from sklearn.preprocessing import LabelEncoder


# Separate features and target

X = df.drop("prognosis", axis=1)

y = df["prognosis"]


# Convert disease names into numbers

encoder = LabelEncoder()

y = encoder.fit_transform(y)


print("Features:")
print(X.head())


print("\nTarget:")
print(y[:5])
from sklearn.model_selection import train_test_split


# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("Training data:")
print(X_train.shape)


print("Testing data:")
print(X_test.shape)


from sklearn.ensemble import RandomForestClassifier


# Create model

model = RandomForestClassifier(
    random_state=42
)


# Train model

model.fit(X_train, y_train)


print("Model training completed!")


from sklearn.metrics import accuracy_score, classification_report


# Prediction

y_pred = model.predict(X_test)


# Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


# Detailed report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


import pickle


# Save model

with open("disease_model.pkl", "wb") as file:
    pickle.dump(model, file)


print("Model saved successfully!")



