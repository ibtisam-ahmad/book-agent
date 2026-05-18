import streamlit as st
from agent import executor
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Book Intelligence Agent",
    page_icon="📚",
    layout="wide"
)

GENRE_PROMPT = """
You are a book genre prediction assistant.
The user has provided a book title or summary as text input.
Your job:
1. Take the raw text and pass it directly to classify_genre_with_naive_bayes tool.
2. Return the predicted genre and confidence clearly.
3. Briefly explain what clues in the text suggest this genre.

User input: {input}
"""

BESTSELLER_PROMPT = """
You are a book commercial success prediction assistant.
The user has provided numerical book metadata.
Your job:
1. Extract these 6 values from the input:
   - publishing_year (integer)
   - avg_rating (float, scale 1-5)
   - ratings_count (integer)
   - sale_price (float)
   - sales_rank (integer, lower = better)
   - author_rating (integer: Novice=1, Intermediate=2, Famous=3, Excellent=4)
2. First call classify_bestseller_with_svm with these as a list.
3. Then call classify_bestseller_with_random_forest with the same list.
4. Compare both results and give a final combined verdict.
5. Explain why the book is predicted as High Seller or Low Seller.

User input: {input}
"""

with st.sidebar:
    st.title("⚙️ Configuration")
    st.success("🟢 Groq — Llama 3 70B")
    st.markdown("**Agent:** ReAct Framework")
    st.markdown("---")
    st.markdown("### 🧠 Models Loaded")
    st.markdown("✅ Naive Bayes — Genre Classifier")
    st.markdown("✅ SVM — Bestseller Predictor")
    st.markdown("✅ Random Forest — Bestseller Predictor")
    st.markdown("---")
    task = st.radio(
        "Select Task",
        ["🎭 Genre Prediction", "💰 Bestseller Prediction"]
    )
    show_trace = st.toggle("Show Agent Reasoning Trace", value=True)

st.title("📚 Book Intelligence Agent")
st.caption("Agentic ML System · ReAct Framework · LangChain · Groq Llama 3")
st.divider()

if task == "🎭 Genre Prediction":
    st.info("**Genre Prediction Mode** — Paste any book title and/or summary. The Naive Bayes NLP classifier will predict the genre.")
    placeholder = "e.g. A young detective investigates mysterious disappearances in a small coastal town..."
    example1 = "A space crew embarks on an interstellar journey to find a new habitable planet after Earth becomes uninhabitable due to climate collapse."
    example2 = "Two strangers meet on a train and fall in love despite coming from completely different worlds and families who disapprove of their relationship."
    example3 = "A seasoned detective with a troubled past hunts a serial killer who leaves cryptic clues at each crime scene in the foggy streets of London."

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🚀 Sci-Fi Example"):
            st.session_state.prefill = example1
    with c2:
        if st.button("💕 Romance Example"):
            st.session_state.prefill = example2
    with c3:
        if st.button("🔍 Crime Example"):
            st.session_state.prefill = example3

else:
    st.info("**Bestseller Prediction Mode** — Provide book metadata. Both SVM and Random Forest will predict commercial success.")
    placeholder = "e.g. published: 2019, avg rating: 4.3, ratings count: 85000, sale price: $14.99, sales rank: 45, author: Famous"
    example1 = "published: 2021, avg rating: 4.7, ratings count: 120000, sale price: 16.99, sales rank: 12, author rating: Excellent"
    example2 = "published: 2005, avg rating: 2.8, ratings count: 3000, sale price: 8.50, sales rank: 890, author rating: Novice"
    example3 = "published: 2018, avg rating: 3.9, ratings count: 45000, sale price: 13.99, sales rank: 200, author rating: Famous"

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("⭐ High Seller Example"):
            st.session_state.prefill = example1
    with c2:
        if st.button("📉 Low Seller Example"):
            st.session_state.prefill = example2
    with c3:
        if st.button("📊 Average Example"):
            st.session_state.prefill = example3

st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_task" not in st.session_state:
    st.session_state.current_task = task

if st.session_state.current_task != task:
    st.session_state.messages = []
    st.session_state.current_task = task

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prefill = st.session_state.get("prefill", "")
prompt = st.chat_input(placeholder)

if prefill and not prompt:
    prompt = prefill
    st.session_state.prefill = ""

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent is reasoning..."):
            try:
                if task == "🎭 Genre Prediction":
                    agent_input = GENRE_PROMPT.format(input=prompt)
                else:
                    agent_input = BESTSELLER_PROMPT.format(input=prompt)

                result = executor.invoke({"input": agent_input})
                answer = result["output"]

                if show_trace and "intermediate_steps" in result and result["intermediate_steps"]:
                    with st.expander("🧠 Agent Reasoning Trace"):
                        for i, step in enumerate(result["intermediate_steps"]):
                            st.markdown(f"**Step {i+1}**")
                            st.code(str(step), language="text")

                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                err = f"Something went wrong: {str(e)}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})

if st.session_state.messages:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()