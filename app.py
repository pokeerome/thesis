import torch
import streamlit as st
import pandas as pd
import re
from transformers import RobertaTokenizer, RobertaForSequenceClassification

# --- Page Config ---
st.set_page_config(page_title="AI Review Detector", page_icon="🤖", layout="centered")

# --- Load Model and Tokenizer ---
@st.cache_resource
def load_model():
    model = RobertaForSequenceClassification.from_pretrained("pokirome/roberta-fake-review-detector")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    return model, tokenizer

model, tokenizer = load_model()

# --- Cleaning Function (same as in training) ---
def clean_text(text):
    text = str(text)
    text = re.sub(r'\s+', ' ', text)       # remove extra spaces
    text = text.strip().lower()            # strip and lowercase
    text = re.sub(r'[^a-z0-9 ]', '', text) # remove punctuation and special chars
    return text

# --- App Title and Description ---
st.title("AI Review Detector")
st.write(
    "Upload a CSV file of product reviews to detect whether they are **AI-generated** or **human-written**."
)

# --- Upload Instructions ---
st.info("""
**Upload Instructions:**
Please upload a CSV file containing your reviews.  
The file must include headers (in this order):

`rating` → the numerical rating (1–5)  
`review` → the text of the product review  

*Notice: All reviews must be from the same category to avoid bias.*

If your review text contains commas, please enclose it in double quotes ("...") to avoid errors.        
""")

# --- File Upload ---
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# --- Initialize session state ---
if "df_results" not in st.session_state:
    st.session_state.df_results = None

# --- Fixed threshold ---
AI_THRESHOLD = 80  # classify as AI if >= 80%

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        # --- Validate CSV Columns ---
        if "rating" not in df.columns or "review" not in df.columns:
            st.error("CSV file must have 'rating' and 'review' columns (in that order).")
        else:
            st.success(f"File uploaded successfully! Total reviews: {len(df)}")

            if st.button("Analyze Reviews"):
                st.info("Processing all reviews... This may take a moment.")
                ai_probs, human_probs, cleaned_reviews = [], [], []

                # --- Clean and process each review ---
                for text in df["review"]:
                    cleaned_text = clean_text(text)
                    cleaned_reviews.append(cleaned_text)

                    inputs = tokenizer(
                        cleaned_text,
                        return_tensors="pt",
                        truncation=True,
                        padding=True,
                        max_length=512
                    )

                    with torch.no_grad():
                        outputs = model(**inputs)
                        logits = outputs.logits
                        probabilities = torch.softmax(logits, dim=1).squeeze()

                    ai_prob = probabilities[1].item() * 100
                    human_prob = probabilities[0].item() * 100
                    ai_probs.append(ai_prob)
                    human_probs.append(human_prob)

                # --- Store results ---
                df["AI_Probability (%)"] = ai_probs
                df["Human_Probability (%)"] = human_probs
                df["Predicted_Label"] = df["AI_Probability (%)"].apply(
                    lambda x: "AI-generated" if x >= AI_THRESHOLD else "Human-written"
                )

                # --- Display original review instead of cleaned text ---
                df = df[["rating", "review", "AI_Probability (%)", "Human_Probability (%)", "Predicted_Label"]]
                df.rename(columns={"review": "Review"}, inplace=True)

                st.session_state.df_results = df.copy()

            # --- Show results if already analyzed ---
            if st.session_state.df_results is not None:
                df_res = st.session_state.df_results.copy()

                # --- Display Results Table ---
                st.subheader("Analysis Results")
                st.dataframe(
                    df_res,
                    use_container_width=True,
                    hide_index=True
                )

                # --- Rating Analysis ---
                st.write("---")
                st.subheader("Rating Analysis")

                # Average with all reviews
                avg_with_ai = df_res["rating"].mean()

                # Average excluding AI-generated reviews
                human_df = df_res[df_res["Predicted_Label"] == "Human-written"]
                if len(human_df) > 0:
                    avg_without_ai = human_df["rating"].mean()
                else:
                    avg_without_ai = None

                # Display both
                st.markdown(f"**Average Rating (with AI-generated reviews):** {avg_with_ai:.2f}")

                if avg_without_ai is not None:
                    st.markdown(f"**Average Rating (without AI-generated reviews):** {avg_without_ai:.2f}")
                else:
                    st.warning("No human-written reviews found to calculate 'without AI' average.")

    except Exception as e:
        st.error(f"Error reading file: {e}")

# --- Footer ---
st.markdown("---")
st.markdown(
    "*Model trained using RoBERTa for AI-generated review detection — developed for thesis research purposes.*"
)
