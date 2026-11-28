import pandas as pd
import matplotlib.pyplot as plt
import re
import os

# Load dataset
data = pd.read_csv("dataset/resume_dataset.csv")

# Create results folder if needed
os.makedirs("results", exist_ok=True)

# Convert text into word counts
data["resume_word_count"] = data["resume_text"].apply(
    lambda x: len(str(x).split())
)

data["job_word_count"] = data["job_description"].apply(
    lambda x: len(str(x).split())
)

# Calculate common keywords
stopwords = {
    "and", "the", "for", "with", "in", "to",
    "of", "a", "is", "on", "from"
}

def keyword_overlap(row):
    resume_words = set(re.findall(
        r"\b[a-zA-Z]+\b", str(row["resume_text"]).lower()
    )) - stopwords

    job_words = set(re.findall(
        r"\b[a-zA-Z]+\b", str(row["job_description"]).lower()
    )) - stopwords

    return len(resume_words.intersection(job_words))

data["keyword_overlap"] = data.apply(keyword_overlap, axis=1)

# Label names
label_names = {
    0: "Unsuitable",
    1: "Partially Suitable",
    2: "Suitable"
}

data["category"] = data["label"].map(label_names)

# Visualization 2: Resume word count
plt.figure(figsize=(7, 5))
plt.hist(data["resume_word_count"], bins=5)
plt.title("Resume Word Count Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Number of Resumes")
plt.savefig("results/resume_word_count.png")
plt.close()

# Visualization 3: Job description word count
plt.figure(figsize=(7, 5))
plt.hist(data["job_word_count"], bins=5)
plt.title("Job Description Word Count")
plt.xlabel("Number of Words")
plt.ylabel("Number of Job Descriptions")
plt.savefig("results/job_word_count.png")
plt.close()

# Visualization 4: Average resume words by category
avg_resume = data.groupby("category")[
    "resume_word_count"
].mean()

plt.figure(figsize=(7, 5))
avg_resume.plot(kind="bar")
plt.title("Average Resume Length by Suitability")
plt.xlabel("Suitability")
plt.ylabel("Average Word Count")
plt.tight_layout()
plt.savefig("results/average_resume_length.png")
plt.close()

# Visualization 5: Keyword overlap
avg_overlap = data.groupby("category")[
    "keyword_overlap"
].mean()

plt.figure(figsize=(7, 5))
avg_overlap.plot(kind="bar")
plt.title("Average Keyword Overlap by Suitability")
plt.xlabel("Suitability")
plt.ylabel("Common Keywords")
plt.tight_layout()
plt.savefig("results/keyword_overlap.png")
plt.close()

# Display findings
print("\nEDA FINDINGS")
print("1. Resume word count distribution:")
print(data["resume_word_count"].describe())

print("\n2. Job description word count:")
print(data["job_word_count"].describe())

print("\n3. Average resume length by suitability:")
print(avg_resume)

print("\n4. Average keyword overlap by suitability:")
print(avg_overlap)

print("\n5. Suitability category counts:")
print(data["category"].value_counts())

print("\nAll four additional charts saved successfully!")