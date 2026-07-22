import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("../dataset/loan_approval.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# ==========================================
# Explore Dataset
# ==========================================

print(df.head())

print("\n------------------")

print(df.shape)

print("\n------------------")

print(df.info())

print("\n------------------")

print(df.describe())

# ==========================================
# Encode Categorical Columns
# ==========================================
print(df["education"].unique())
print(df["self_employed"].unique())
print(df["loan_status"].unique())
education_encoder = LabelEncoder()
employment_encoder = LabelEncoder()
status_encoder = LabelEncoder()

# Remove extra spaces from values
df["education"] = df["education"].str.strip()
df["self_employed"] = df["self_employed"].str.strip()
df["loan_status"] = df["loan_status"].str.strip()

# Encode columns
df["education"] = education_encoder.fit_transform(df["education"])

df["self_employed"] = employment_encoder.fit_transform(df["self_employed"])

df["loan_status"] = status_encoder.fit_transform(df["loan_status"])

# ==========================================
# Separate Features and Target
# ==========================================

X = df.drop("loan_status", axis=1)

Y = df["loan_status"]

# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ==========================================
# Create Decision Tree Model
# ==========================================

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

# ==========================================
# Train Model
# ==========================================

model.fit(X_train, Y_train)

# ==========================================
# Prediction
# ==========================================

Y_pred = model.predict(X_test)

# ==========================================
# Evaluation
# ==========================================

print("\nAccuracy")

print(accuracy_score(Y_test, Y_pred))

print("\nConfusion Matrix")

print(confusion_matrix(Y_test, Y_pred))

print("\nClassification Report")

print(classification_report(Y_test, Y_pred))

print("\nModel Score")

print(model.score(X_test, Y_test))

# ==========================================
# Feature Importance
# ==========================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance\n")

print(importance)
######------ Feature Importance Graph

plt.figure(figsize=(10,6))

plt.bar(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

####------visualize decision tree---------####
plt.figure(figsize=(18,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Rejected","Approved"],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Loan Approved Decision Tree")
plt.show()


#######----predict new User-------######

# ==========================================
# Predict New Applicant
# ==========================================

# ==========================================
# Predict New Applicant
# ==========================================

def predict_loan():

    print("\n========== Enter Applicant Details ==========\n")

    loan_id = int(input("Loan ID : "))
    no_of_dependents = int(input("Number of Dependents : "))

    education = input("Education (Graduate/Not Graduate) : ").strip()

    self_employed = input("Self Employed (Yes/No) : ").strip()

    income_annum = int(input("Annual Income : "))

    loan_amount = int(input("Loan Amount : "))

    loan_term = int(input("Loan Term : "))

    cibil_score = int(input("CIBIL Score : "))

    residential_assets_value = int(input("Residential Assets Value : "))

    commercial_assets_value = int(input("Commercial Assets Value : "))

    luxury_assets_value = int(input("Luxury Assets Value : "))

    bank_asset_value = int(input("Bank Asset Value : "))

    # Encode categorical values
    education = education_encoder.transform([education])[0]

    self_employed = employment_encoder.transform([self_employed])[0]

    applicant = pd.DataFrame({
        "loan_id": [loan_id],
        "no_of_dependents": [no_of_dependents],
        "education": [education],
        "self_employed": [self_employed],
        "income_annum": [income_annum],
        "loan_amount": [loan_amount],
        "loan_term": [loan_term],
        "cibil_score": [cibil_score],
        "residential_assets_value": [residential_assets_value],
        "commercial_assets_value": [commercial_assets_value],
        "luxury_assets_value": [luxury_assets_value],
        "bank_asset_value": [bank_asset_value]
    })

    prediction = model.predict(applicant)

    probability = model.predict_proba(applicant)

    print("\n========== RESULT ==========\n")

    if prediction[0] == 1:
        print("Loan Approved")
    else:
        print("Loan Rejected")

    print(f"Rejected Probability : {probability[0][0]*100:.2f}%")
    print(f"Approved Probability : {probability[0][1]*100:.2f}%")
# ============================================
# Step 11 : Ask User
# ============================================

while True:

    choice = input("\nDo you want to predict a new applicant? (y/n): ").lower()

    if choice == "y":
        predict_loan()

    elif choice == "n":
        print("\nThank You!")
        break

    else:
        print("Invalid Choice! Enter y or n.")

