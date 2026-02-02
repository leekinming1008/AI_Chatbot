"""
Event document chatbot — entry point.
Run with: streamlit run app.py
"""

from dotenv import load_dotenv

from chatbot_ui import render_chatbot_ui

load_dotenv()

render_chatbot_ui()
