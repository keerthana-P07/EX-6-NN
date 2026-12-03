<H3>ENTER YOUR NAME P KEERTHANA</H3>
<H3>ENTER YOUR REGISTER NO. 212225230138</H3>
<H3>EX. NO.6</H3>
<H3>DATE:03-12-2026</H3>
<H1 ALIGN =CENTER>Chronic Kidney Disease (CKD) Prediction Using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict heart attack using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the heart disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data.iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>
```

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset
url = "https://raw.githubusercontent.com/aiplanethub/Datasets/master/Chronic%20Kidney%20Disease%20%28CKD%29%20Dataset/ChronicKidneyDisease.csv"

data = pd.read_csv(url)

# Clean column names
data.columns = data.columns.str.strip()

# Remove ID column if present
if 'id' in data.columns:
    data = data.drop(columns=['id'])

# Separate features and labels
X = data.drop(columns=['classification'])
y = data['classification'].astype(str).str.strip()

# Clean missing values and spaces
X = X.replace(['?', '\t?', ''], np.nan)

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = X[col].astype(str).str.strip()
        X[col] = X[col].replace(['?', 'nan', ''], np.nan)

# Convert numeric columns
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce') if col in [
        'age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc',
        'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc'
    ] else X[col]

# Encode categorical features
X = pd.get_dummies(X, dummy_na=True)

# Encode target labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle missing values
imputer = SimpleImputer(strategy='median')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Normalize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create MLP model
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50, 25),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    alpha=0.001,
    max_iter=2000,
    early_stopping=True,
    random_state=42
)

# Train the model
training_loss = mlp.fit(X_train, y_train).loss_curve_

# Make predictions
y_pred = mlp.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")

# Plot error convergence
plt.plot(training_loss)
plt.title("MLP Training Loss Convergence")
plt.xlabel("Iteration")
plt.ylabel("Training Loss")
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(
    y_test, y_pred, target_names=encoder.classes_
)

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(classification_rep)



<H3>Output:</H3>
<img width="792" height="612" alt="image" src="https://github.com/user-attachments/assets/6cd57879-2ad3-4fdb-aacb-759b9684f126" />
<img width="567" height="302" alt="image" src="https://github.com/user-attachments/assets/03ddb416-07a7-4fbd-8c85-f3e569aa16e6" />




<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the heart attack using python.
