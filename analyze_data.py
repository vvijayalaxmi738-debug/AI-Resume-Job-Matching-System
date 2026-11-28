import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/resume_dataset.csv")

# Display the first five records
print("RESUME DATASET")
print(data.head())

# Display dataset information
print("\nDATASET INFORMATION")
print(data.info())

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Count suitability labels
print("\nSUITABILITY COUNTS")
print(data["label"].value_counts())

# STEP 2: DATA VISUALIZATION

import matplotlib.pyplot as plt

# Count suitability labels
label_counts = data["label"].value_counts().sort_index()

# Create bar chart
plt.figure(figsize=(7, 5))

plt.bar(
    ["Unsuitable", "Partially Suitable", "Suitable"],
    label_counts.values
)

plt.title("Resume and Job Suitability Distribution")
plt.xlabel("Suitability")
plt.ylabel("Number of Candidates")

plt.savefig("results/suitability_chart.png")

plt.show()

print("Chart saved successfully!")