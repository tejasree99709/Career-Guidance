import streamlit as st
import pandas as pd
import numpy as np
import pickle
import PyPDF2
import re
import datetime
from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

ROLE_SKILLS = {
    "AI / ML Specialist": [
        "python", "machine learning", "deep learning",
        "tensorflow", "pytorch", "numpy", "pandas"
    ],
    "Software Developer": [
        "java", "python", "c++", "data structures",
        "algorithms", "spring", "backend", "api"
    ],
    "Database Administrator": [
        "sql", "mysql", "postgres", "oracle",
        "database", "normalization", "indexing"
    ],
    "Networking Engineer": [
        "tcp/ip", "routing", "switching",
        "ccna", "network security"
    ],
    "Graphics Designer": [
        "photoshop", "figma", "ui", "ux",
        "illustrator", "design"
    ],
    "Software Tester": [
        "testing", "selenium", "manual testing",
        "automation", "test cases"
    ]
}

# -------------------- PAGE STATE --------------------
if "page" not in st.session_state:
    st.session_state.page = "home"

def set_page(page_name):
    st.session_state.page = page_name

# -------------------- BACKGROUND --------------------
def add_bg_from_url():
    st.markdown(
        """
        <style>
        .stApp {
            background-image: url("https://www.solidbackgrounds.com/images/1920x1080/1920x1080-pastel-pink-solid-color-background.jpg");
            background-attachment: fixed;
            background-size: cover;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# -------------------- HOME PAGE --------------------
def home_page():
    add_bg_from_url()

    st.markdown(
    """
    <style>
    .role-card {
        background-color: #ffffff;
        width: 100%;
        min-height: 160px;
        padding: 25px 30px;
        border-radius: 18px;
        box-shadow: 0 6px 15px rgba(0,0,0,0.18);
        margin-bottom: 20px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .role-card h4 {
        font-size: 22px;
        margin-bottom: 10px;
    }

    .role-card p {
        font-size: 18px;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)
      
    st.title("🎓 AI Career Guidance System")
    st.subheader("Choose how you want career guidance")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📊 Skill-Based Prediction", use_container_width=True):
            set_page("skills")

    with col2:
        if st.button("📄 Resume Analyzer", use_container_width=True):
            set_page("resume")

    with col3:
        if st.button("🤖 Career Chatbot", use_container_width=True):
            set_page("chatbot")


# -------------------- SKILL PREDICTION PAGE --------------------
def skill_prediction_page():
    add_bg_from_url()
    st.button("⬅ Back to Home", on_click=lambda: set_page("home"))

    st.title("Career Role Prediction")
    st.subheader("Attempt the questionnaire to predict the best role for you")
    st.subheader("Rate your skills from 1 (Low) to 6 (Excellent)")

    def user_input_features():
        data = {
            'Database Fundamentals': st.selectbox("1) Database Fundamentals", [1,2,3,4,5,6]),
            'Computer Architecture': st.selectbox("2) Computer Architecture", [1,2,3,4,5,6]),
            'Distributed Computing Systems': st.selectbox("3) Distributed Computing Systems", [1,2,3,4,5,6]),
            'Cyber Security': st.selectbox("4) Cyber Security", [1,2,3,4,5,6]),
            'Computer Networks': st.selectbox("5) Computer Networks", [1,2,3,4,5,6]),
            'Software Development': st.selectbox("6) Software Development", [1,2,3,4,5,6]),
            'Programming Skills': st.selectbox("7) Programming Skills", [1,2,3,4,5,6]),
            'Project Management': st.selectbox("8) Project Management", [1,2,3,4,5,6]),
            'Computer Forensics Fundamentals': st.selectbox("9) Computer Forensics Fundamentals", [1,2,3,4,5,6]),
            'Technical Communication': st.selectbox("10) Technical Communication", [1,2,3,4,5,6]),
            'AI ML': st.selectbox("11) AI / ML", [1,2,3,4,5,6]),
            'Software Engineering': st.selectbox("12) Software Engineering", [1,2,3,4,5,6]),
            'Business Analysis': st.selectbox("13) Business Analysis", [1,2,3,4,5,6]),
            'Communication Skills': st.selectbox("14) Communication Skills", [1,2,3,4,5,6]),
            'Data Science': st.selectbox("15) Data Science", [1,2,3,4,5,6]),
            'Troubleshooting Skills': st.selectbox("16) Troubleshooting Skills", [1,2,3,4,5,6]),
            'Graphics Designing': st.selectbox("17) Graphics Designing", [1,2,3,4,5,6])
        }
        return pd.DataFrame(data, index=[0])

    input_df = user_input_features()
    st.write(input_df)

    model = pickle.load(open("bestmodel.pkl", "rb"))
    prediction = model.predict(input_df)[0]

    roles = [
        'AI ML Specialist','API Specialist','Application Support Engineer',
        'Business Analyst','Customer Service Executive','Cyber Security Specialist',
        'Data Scientist','Database Administrator','Graphics Designer',
        'Hardware Engineer','Helpdesk Engineer','Information Security Specialist',
        'Networking Engineer','Project Manager','Software Developer',
        'Software Tester','Technical Writer'
    ]

    pred = roles[prediction]
    st.subheader(f"✅ Predicted Role: {pred}")

# -------------------- RESUME PAGE --------------------
def resume_page():
    add_bg_from_url()
    st.button("⬅ Back to Home", on_click=lambda: set_page("home"))

    st.title("📄 Resume Analyzer with Role Score")
    st.subheader("Upload your resume and check role suitability")

    uploaded_file = st.file_uploader("Upload Resume (PDF only)", type=["pdf"])

    if uploaded_file is not None:
        reader = PyPDF2.PdfReader(uploaded_file)
        resume_text = ""

        for page in reader.pages:
            resume_text += page.extract_text() or ""

        resume_text = resume_text.lower()

        st.subheader("🔍 Detected Suitable Roles")

        detected_roles = []

        for role, skills in ROLE_SKILLS.items():
            matched = sum(1 for skill in skills if skill in resume_text)
            if matched >= 2:
                detected_roles.append(role)

        if detected_roles:
            for role in detected_roles:
                st.write("✅", role)
        else:
            st.warning("No strong role detected. Please select a role manually.")

        # ---------- Role Selection ----------
        st.subheader("🎯 Select Target Role")
        selected_role = st.selectbox(
            "Choose the role you are aiming for:",
            list(ROLE_SKILLS.keys())
        )

        # ---------- Resume Score ----------
        required_skills = ROLE_SKILLS[selected_role]
        matched_skills = [s for s in required_skills if s in resume_text]
        missing_skills = [s for s in required_skills if s not in resume_text]

        score = int((len(matched_skills) / len(required_skills)) * 100)

        st.subheader("📊 Resume Match Score")
        st.progress(score)
        st.write(f"**Score:** {score}/100")

        # ---------- Skill Feedback ----------
        st.subheader("✅ Skills Found")
        if matched_skills:
            for skill in matched_skills:
                st.write("✔", skill)
        else:
            st.write("No relevant skills found.")

        st.subheader("❌ Skills Missing")
        if missing_skills:
            for skill in missing_skills:
                st.write("✘", skill)
        else:
            st.write("Great! No major skill gaps.")

        # ---------- Improvement Tips ----------
        st.subheader("📌 Resume Improvement Suggestions")

        if "project" not in resume_text:
            st.write("• Add academic or personal projects")

        if "internship" not in resume_text:
            st.write("• Mention internships or real-world experience")

        if not re.search(r"github|portfolio", resume_text):
            st.write("• Add GitHub or portfolio links")

        if score < 50:
            st.write("• Focus on learning missing core skills for this role")

        elif score < 75:
            st.write("• Strengthen projects related to this role")

        else:
            st.success("🔥 Strong resume for this role! You are job-ready.")


# -------------------- CHATBOT PAGE --------------------
def chatbot_page():
    add_bg_from_url()
    st.button("⬅ Back to Home", on_click=lambda: set_page("home"))

    st.title("🤖 AI Career Chatbot (Free)")
    st.subheader("Ask anything about careers, skills, roadmaps, jobs")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert AI Career Guidance Assistant. "
                    "Guide students on careers, skills, internships, "
                    "learning paths, FAANG preparation, and job roles clearly."
                )
            }
        ]

    for msg in st.session_state.messages[1:]:
        st.chat_message(msg["role"]).write(msg["content"])

    user_input = st.chat_input("Ask your question...")

    if user_input:
        st.session_state.messages.append(
            {"role": "user", "content": user_input}
        )

        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=st.session_state.messages,
                temperature=0.6
            )

            reply = response.choices[0].message.content

        except Exception as e:
            reply = f"⚠️ Error: {str(e)}"

        st.session_state.messages.append(
            {"role": "assistant", "content": reply}
        )

        st.chat_message("assistant").write(reply)


# -------------------- ROUTER --------------------
if st.session_state.page == "home":
    home_page()
elif st.session_state.page == "skills":
    skill_prediction_page()
elif st.session_state.page == "resume":
    resume_page()
elif st.session_state.page == "chatbot":
    chatbot_page()
