import pandas as pd
import re

# Step 1: Load the original dataset
data = pd.read_csv("dataset/resume_dataset.csv")

print("Original Dataset:")
print(data.head())


# Step 2: Create a text cleaning function
def clean_text(text):

    # Convert text to lowercase
    text = str(text).lower()

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Step 3: Clean resume text
data["clean_resume"] = data["resume_text"].apply(clean_text)

# Step 4: Clean job description
data["clean_job_description"] = data[
    "job_description"
].apply(clean_text)


# Step 5: Combine both cleaned texts
data["combined_text"] = (
    data["clean_resume"] + " " +
    data["clean_job_description"]
)


# Step 6: Display cleaned data
print("\nCLEANED RESUME TEXT:")
print(data["clean_resume"].head())

print("\nCLEANED JOB DESCRIPTION:")
print(data["clean_job_description"].head())


# Step 7: Save processed dataset
data.to_csv(
    "dataset/processed_dataset.csv",
    index=False
)

print("\nText preprocessing completed successfully!")
print("Processed dataset saved!")