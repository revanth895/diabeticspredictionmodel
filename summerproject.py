import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_excel("diabetes_prediction_.xlsx")

print("First 5 rows of dataset:")
print(df.head())

if 'Diabetic' in df.columns:
    df['Diabetic'] = pd.to_numeric(df['Diabetic'], errors='coerce')
    df['Diabetic'] = df['Diabetic'].fillna(0) # Fill NaNs with 0
    df['Diabetic'] = df['Diabetic'].apply(lambda x: 1 if x > 0 else 0).astype(int)
else:
    print("Error: 'Diabetic' target column not found in the dataset.")
    exit()

for col in ['Age', 'BMI', 'Glucose', 'BloodPressure']:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())
    else:
        print(f"Warning: Column '{col}' not found in the dataset.")

if 'FamilyHistory' in df.columns:
    mapping = {'Yes': 1, 'No': 0}
    df['FamilyHistory'] = df['FamilyHistory'].map(mapping).fillna(0).astype(int)
    
else:
    print("Warning: 'FamilyHistory' column not found. Model performance might be affected.")

features = ['Age', 'BMI', 'Glucose', 'BloodPressure', 'FamilyHistory']
target = 'Diabetic'

df = df.dropna(subset=features + [target])

if not all(val in [0, 1] for val in df[target].unique()):
    print(f"Critical Error: '{target}' column is not binary (0 or 1) after preprocessing.")
    print(f"Unique values in '{target}': {df[target].unique()}")
    exit()

X = df[features]
y = df[target]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y) # Added stratify=y


model = LogisticRegression(class_weight='balanced', random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nLogistic Regression Accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Diabetic', 'Diabetic'])) # Added target_names for clarity
