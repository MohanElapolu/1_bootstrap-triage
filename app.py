import streamlit as st, joblib
from pathlib import Path

tfidf = joblib.load(Path("artifacts/tfidf.joblib"))
clf   = joblib.load(Path("artifacts/logreg.joblib"))
labels = list(clf.classes_)

st.title("Bootstrap-Triage Classifier")
txt = st.text_area("Enter a message:", height=120)
if st.button("Predict") and txt.strip():
    X = tfidf.transform([txt])
    proba = clf.predict_proba(X)[0]
    pred = clf.predict(X)[0]
    st.write(f"**Prediction:** {pred}")
    st.write({labels[i]: float(proba[i]) for i in range(len(labels))})
