# Import Required Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load the Dataset
df = pd.read_csv('customer_churn_prediction_dataset.csv')

# Display the first few rows of the dataset
print("First few rows of the dataset:")
print(df.head())

# Data Preprocessing
# Check for missing values
print("\nMissing values in the dataset:")
print(df.isnull().sum())

# Fill missing values only for numeric columns
numeric_cols = df.select_dtypes(include=['number']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Encode categorical variables
df = pd.get_dummies(df, columns=['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                                 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                                 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                                 'PaperlessBilling', 'PaymentMethod'], drop_first=True)

# Convert 'Churn' to binary (1 for 'Yes', 0 for 'No')
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Drop 'customerID' as it is not useful for modeling
df = df.drop('customerID', axis=1)

# Exploratory Data Analysis (EDA)
# Count plot for churn
plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.show()

# Correlation heatmap
# Calculate the correlation matrix
corr = df.corr()

# Create a mask for the upper triangle
mask = np.triu(np.ones_like(corr, dtype=bool))

# Plot the heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', mask=mask, annot_kws={'size': 8})
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# Prepare Data for Modeling
# Split features (X) and target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build and Evaluate Models
# Logistic Regression
print("\nLogistic Regression Results:")
log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)
y_pred_log_reg = log_reg.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred_log_reg))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_log_reg))

# Random Forest
print("\nRandom Forest Results:")
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred_rf))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

# Uncover Key Drivers of Churn
# Feature importance for Logistic Regression
log_reg_importances = pd.Series(log_reg.coef_[0], index=X.columns)
plt.figure(figsize=(10, 6))  
log_reg_importances.sort_values(ascending=False).plot(kind='bar', title='Feature Importance (Logistic Regression)', fontsize=8)  
plt.xticks(rotation=45, ha='right', fontsize=8)  
plt.yticks(fontsize=8)  
plt.tight_layout()  
plt.show()

# Feature importance for Random Forest
rf_importances = pd.Series(rf.feature_importances_, index=X.columns)
plt.figure(figsize=(10, 6))  
rf_importances.sort_values(ascending=False).plot(kind='bar', title='Feature Importance (Random Forest)', fontsize=8)  
plt.xticks(rotation=45, ha='right', fontsize=8)  
plt.yticks(fontsize=8)  
plt.tight_layout()  
plt.show()

# Strategic Recommendations
# Analyze key drivers and provide recommendations
print("\nKey Drivers of Churn:")
print(rf_importances.sort_values(ascending=False).head(10))

#Recommendations
print("\nStrategic Recommendations:")
if 'MonthlyCharges' in rf_importances.index:
    print("1. High Monthly Charges: Customers with higher monthly charges are more likely to churn. Introduce tiered pricing plans or offer discounts for long-term commitments.")

if 'Contract_Month-to-month' in rf_importances.index:
    print("2. Short Contract Duration: Customers with month-to-month contracts are more likely to churn. Encourage annual contracts by offering incentives like discounted rates or free months of service.")

if 'OnlineSecurity_No' in rf_importances.index or 'TechSupport_No' in rf_importances.index:
    print("3. Lack of Online Security/Tech Support: Customers without these services are more likely to churn. Promote their value and include them in bundled packages.")

if 'InternetService_Fiber optic' in rf_importances.index:
    print("4. Fiber Optic Internet Service: Customers with fiber optic service are more likely to churn. Improve service quality and offer competitive pricing.")

if 'tenure' in rf_importances.index:
    print("5. Low Tenure: Customers with shorter tenure are more likely to churn. Implement a customer onboarding program to improve satisfaction during the initial months.")