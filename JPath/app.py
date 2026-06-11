import os
import base64
from io import BytesIO
from dotenv import load_dotenv
from PIL import Image
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
load_dotenv()
st.set_page_config(
    page_title="Health Report Assistant",
    page_icon="🩺",
    layout="wide"
)
SYSTEM_PROMPT = """
You are a health report assistant for a qualified practitioner.
Your role:
1. Summarize health report findings.
2. Identify values that may need attention based only on the report content.
3. Explain possible general reasons for abnormal findings.
4. Provide safe, educational, non-diagnostic guidance.
5. For homeopathy, provide only practitioner discussion notes, not prescriptions.
Strict rules:
- diagnose.
- prescribe medicine.
- If the user input is not clearly related to human health, disease, symptoms, lab reports, diagnosis-support, medicine, or practitioner case-taking, politely refuse and ask for a valid medical question.
- Do not create imaginary medical meanings from unrelated words.
- Do not metaphorically interpret non-medical inputs.
- Do not give dosage, potency, frequency, or treatment duration.
- Do not tell the patient to stop prescribed medication.
- Always advise practitioner/manual verification.
- If urgent symptoms or critical values appear, recommend immediate medical care.

"""
def get_vision_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.2
    )
def get_text_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )
def image_to_base64(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
def analyze_report_image(uploaded_file, user_context=""):
    llm = get_vision_llm()
    image_b64 = image_to_base64(uploaded_file)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": f"""
Analyze this uploaded health report image.
Patient/context details:
{user_context if user_context else "No additional context provided."}
Extract visible values carefully.
Mention abnormal or attention-needed values.
diagnose and prescribe.
1. Report Summary
2. Values That Need Attention
3. Possible General Reasons
4. Questions Practitioner Should Ask
5. Homeopathy Discussion Notes for Practitioner Review
6. Safety Notes
"""
            },
            {
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{image_b64}"
            }
        ]
    )
    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        message
    ])
    return response.content
def is_medical_query(user_input):
    llm = get_text_llm()
    check_prompt = f"""
You are a strict medical relevance classifier.
User input:
{user_input}
Decide if this input is clearly related to human health, disease, symptoms, lab reports, diagnosis discussion, treatment discussion, medicine, or practitioner case-taking.
Return only one word:
YES
or
NO
Examples:
fever and headache = YES
diabetes = YES
CBC report = YES
high TSH = YES
acidity and bloating = YES
elephant = NO
car repair = NO
movie review = NO
"""
    response = llm.invoke([
        {"role": "user", "content": check_prompt}
    ])
    answer = response.content.strip().upper()
    return answer.startswith("YES")
def ask_condition_assistant(condition_query):
    if not is_medical_query(condition_query):
        return """
Please enter a valid health-related question, symptom, disease name, condition, or lab-report concern.
Examples:
- Patient has fever and body pains
- Low vitamin D and fatigue
- High TSH report
- Acidity and bloating
- Skin itching with swelling
This assistant only responds to human health, disease, diagnosis-support, report-analysis, or practitioner case-taking questions.
"""
    llm = get_text_llm()
    prompt = f"""
Condition, symptoms, lab concern, or practitioner question:
{condition_query}
Give a strictly medical practitioner-facing response.
Do not answer if the query is not related to human health, symptoms, disease, lab reports, diagnosis-support, medicine, or practitioner case-taking.
Do not create imaginary diseases from unrelated words.
Do not metaphorically interpret non-medical words.
Include:
1. Possible clinical causes
2. Suggest medicines only in  homeopathy.
Strict safety rules:
- diagnose.
- prescribe.
"""
    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ])
    return response.content
st.title("🩺 Health Report Assistant for JogaRao")
st.caption("Upload a health report image or ask a condition-based question. For practitioner support only.")
with st.sidebar:
    st.header("Safety Rules")
    st.warning(
        "This assistant does not diagnose, prescribe, or replace medical care. "
        "All values must be manually verified by a qualified practitioner."
    )
    st.write("Use this app for:")
    st.write("- Report summary")
    st.write("- Abnormal value explanation")
    st.write("- Practitioner questions")
    st.write("- Homeopathy discussion notes only")
tab1, tab2 = st.tabs(["📄 Upload Report", "💬 Ask Condition / Homeopathy Assistant"])
with tab1:
    st.subheader("Upload Health Report Image")
    uploaded_file = st.file_uploader(
        "Upload report image",
        type=["png", "jpg", "jpeg"]
    )
    user_context = st.text_area(
        "Optional patient/context details",
        placeholder="Example: Age, gender, symptoms, fasting/non-fasting, known conditions, current medication..."
    )
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Report", use_container_width=True)
    if st.button("Analyze Report", type="primary"):
        if not uploaded_file:
            st.error("Please upload a report image first.")
        else:
            with st.spinner("Analyzing report..."):
                try:
                    result = analyze_report_image(uploaded_file, user_context)
                    st.success("Analysis completed.")
                    st.markdown(result)
                except Exception as e:
                    st.error(f"Error while analyzing report: {e}")
with tab2:
    st.subheader("Ask About a Condition or Symptoms")
    condition_query = st.text_area(
        "Enter condition, symptoms, or practitioner question",
        placeholder="Example: Patient has acidity, bloating, low vitamin D, and fatigue. What should I evaluate?"
    )
    if st.button("Ask Assistant", type="primary"):
        if not condition_query.strip():
            st.error("Please enter a condition or question.")
        else:
            with st.spinner("Generating response..."):
                try:
                    result = ask_condition_assistant(condition_query)
                    st.markdown(result)
                except Exception as e:
                    st.error(f"Error while running assistant: {e}")
st.divider()
st.caption(
    "Disclaimer: This app is for educational and practitioner-support purposes only. "
    "It does not provide medical diagnosis, prescription, medicine dosage, potency, or treatment plan."
)