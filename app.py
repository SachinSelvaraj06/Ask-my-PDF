import streamlit as st
import requests

st.set_page_config(page_title="Ask My PDF", layout="centered")
st.title("📄 Ask Your PDF ")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
question = st.text_input("Enter your question about the PDF")

if uploaded_file and question:
    if st.button("Get Answer"):
        with st.spinner("Processing..."):
            files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
            data = {"question": question}

            try:
                response = requests.post("http://127.0.0.1:8000/ask", files=files, data=data)
                if response.status_code == 200:
                    answer = response.json()["answer"]
                    st.success("Answer:")
                    st.write(answer)
                else:
                    st.error(f"API Error: {response.status_code}")
            except Exception as e:
                st.error(f"Request failed: {e}")
