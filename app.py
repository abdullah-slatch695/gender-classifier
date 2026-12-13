import os, urllib.request
import streamlit as st
from fastai.vision.all import *

MODEL_URL = "https://github.com/abdullah-slatch695/gender-classifier/releases/download/v1/model.pkl"

st.title("Man or woman? (learning demo)")
st.caption("A small student project. It makes mistakes and shouldn't be used to judge real people. Uploads aren't saved.")

@st.cache_resource
def load_model():
    if not os.path.exists('model.pkl'):
        with st.spinner('Downloading model (first run only)...'):
            urllib.request.urlretrieve(MODEL_URL, 'model.pkl')
    return load_learner('model.pkl', cpu=True)

learn = load_model()

file = st.file_uploader("Upload a photo", type=['jpg', 'jpeg', 'png'])
if file:
    img = PILImage.create(file)
    st.image(img.to_thumb(400))
    label, _, probs = learn.predict(img)
    st.subheader(f"Prediction: {label}")
    for name, p in zip(learn.dls.vocab, probs):
        st.progress(float(p), text=f"{name}: {float(p):.1%}")