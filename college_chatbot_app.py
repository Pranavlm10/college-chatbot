import streamlit as st
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------
# 1️⃣ College Chatbot Data
# -----------------------
faq_pairs = {
    "what courses are offered": "We offer B.Tech in CSE, AI, CSOT,EEE,ECE, and Mechanical Engineering.",
    "what are the admission criteria": "Admission is based on entrance exam scores and academic merit.",
    "how to contact the college": "You can contact us at info@college.edu or call 0000000000.",
    "where is the college located": "Our college is located in Chengannur,kerala.",
    "what is the college timing": "College timing is from 9:00 AM to 4:20 PM, Monday to Friday.",
    "who is the principal": "Our principal is Dr. Anoop, Ph.D. in Computer Science.",
    "what clubs are available": "We have AI Club, Coding Club, Robotics Club, and Sports Club.",
    "how to apply for hostel": "You can apply for hostel accommodation during admission registration."
}

# -----------------------
# 2️⃣ Chatbot Response Function
# -----------------------
def chatbot_response(user_input):
    user_input = user_input.lower().translate(str.maketrans('', '', string.punctuation))
    questions = list(faq_pairs.keys())

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(questions + [user_input])

    similarity = cosine_similarity(vectors[-1], vectors[:-1])
    index = similarity.argsort()[0][-1]

    if similarity[0][index] > 0.3:
        return faq_pairs[questions[index]]
    else:
        return "I'm sorry, I don't understand that. Please ask another question."

# -----------------------
# 3️⃣ Streamlit App Layout
# -----------------------
st.set_page_config(page_title="🎓 AI College Chatbot", layout="centered")

st.title("🎓 AI College Chatbot")
st.markdown("Hi! I’m your college assistant. Ask me anything about the campus, courses, or admissions!")

# Maintain chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# User input field
user_input = st.text_input("You:", placeholder="Type your question here...")

# When user presses Enter
if user_input:
    bot_response = chatbot_response(user_input)
    st.session_state["chat_history"].append(("You", user_input))
    st.session_state["chat_history"].append(("Bot", bot_response))

# Display chat history
for sender, message in st.session_state["chat_history"]:
    if sender == "You":
        st.markdown(f"**🧑‍🎓 You:** {message}")
    else:
        st.markdown(f"**🤖 Bot:** {message}")

# Add footer
st.markdown("---")
st.markdown("Developed by *PRANAV SANTOSH* — Computer Science (AI)")
