import streamlit as st
import pandas as pd
import joblib
import re
import io
import os
from PyPDF2 import PdfReader

# Page configuration
st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="📄",
    layout="wide"
)

# Application title
st.title("📄 AI-Based Resume and Job Matching System")
st.write("Upload your resume and compare it with a job description.")

# Skill list
SKILLS = [
    "python", "java", "c++", "sql", "html", "css",
    "javascript", "react", "machine learning",
    "data analysis", "data science", "pandas",
    "numpy", "excel", "power bi", "tableau",
    "deep learning", "flask", "django", "streamlit",
    "communication", "statistics", "git"
]

# Extract skills
def extract_skills(text):
    text = text.lower()
    found = []

    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"

        if re.search(pattern, text):
            found.append(skill)

    return found


# Extract text from PDF
def extract_pdf_text(pdf_file):
    reader = PdfReader(io.BytesIO(pdf_file.read()))
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# Resume input
st.header("1. Upload Your Resume")

uploaded_file = st.file_uploader(
    "Upload resume PDF",
    type=["pdf"]
)

resume_text = st.text_area(
    "Or paste your resume text here",
    height=180
)

# Job description input
st.header("2. Enter Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=180
)

# Analyze button
if st.button("Analyze Resume", type="primary"):

    if uploaded_file is not None:
        try:
            resume = extract_pdf_text(uploaded_file)
        except Exception as error:
            st.error(f"Could not read PDF: {error}")
            st.stop()
    else:
        resume = resume_text

    if not resume.strip():
        st.warning("Please upload a PDF or enter resume text.")
        st.stop()

    if not job_description.strip():
        st.warning("Please enter a job description.")
        st.stop()

    # Extract skills
    resume_skills = extract_skills(resume)
    job_skills = extract_skills(job_description)

    matched_skills = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing_skills = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    # Calculate skill matching score
    if job_skills:
        score = round(
            len(matched_skills) / len(job_skills) * 100,
            2
        )
    else:
        score = 0
        st.warning(
            "No recognized skills were found in the job description."
        )

    # Determine suitability category from skill score
    if score >= 70:
        category = "Suitable"
    elif score >= 40:
        category = "Partially Suitable"
    else:
        category = "Unsuitable"

    # Display results
    st.header("3. Resume Analysis Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Skill Matching Score", f"{score}%")

    with col2:
        st.metric("Suitability", category)

    st.progress(score / 100)

    # Matched skills
    st.subheader("✅ Matched Skills")

    if matched_skills:
        st.write(", ".join(matched_skills))
    else:
        st.write("No matching skills found.")

    # Missing skills
    st.subheader("❌ Missing Skills")

    if missing_skills:
        st.write(", ".join(missing_skills))
    else:
        st.write("No missing recognized skills.")

    # Resume skills
    st.subheader("Resume Skills")
    st.write(", ".join(resume_skills) if resume_skills else "None found")

    # Machine learning prediction
    st.subheader("🤖 Machine Learning Prediction")

    model_path = "models/best_model.pkl"

    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)

            combined_text = resume + " " + job_description

            prediction = model.predict([combined_text])[0]

            labels = {
                0: "Unsuitable",
                1: "Partially Suitable",
                2: "Suitable"
            }

            st.write(
                "Predicted category:",
                labels.get(int(prediction), str(prediction))
            )

            st.caption(
                "This is an experimental prediction based on the "
                "current small sample dataset."
            )

        except Exception as error:
            st.error(f"Model prediction error: {error}")

    # Explanation
    st.subheader("Analysis Explanation")

    st.write(
        f"The resume matches {len(matched_skills)} out of "
        f"{len(job_skills)} recognized job skills."
    )

    st.write(
        f"The skill matching score is {score}%, "
        f"and the suitability category is {category}."
    )

    st.success("Resume analysis completed!")
    # Display Project Visualizations
from pathlib import Path

st.header("Project Visualizations")

results_folder = Path(__file__).parent / "results"

charts = {
    "Suitability Chart": "suitability_chart.png",
    "Keyword Overlap Chart": "keyword_overlap.png",
    "Resume Word Count": "resume_word_count.png",
    "Job Word Count": "job_word_count.png",
    "Average Resume Length": "average_resume_length.png"
}

for title, filename in charts.items():
    image_path = results_folder / filename

    if image_path.exists():
        st.subheader(title)
        st.image(str(image_path), use_container_width=True)
    else:
        st.warning(f"Chart not found: {filename}")