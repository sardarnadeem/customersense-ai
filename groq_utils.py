import os
from dotenv import load_dotenv
from groq import Groq


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def get_groq_client():
    """
    Creates and returns a Groq client.
    """
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

    return Groq(api_key=GROQ_API_KEY)


def ask_groq(prompt, model="llama-3.1-8b-instant"):
    """
    Sends a prompt to Groq and returns the AI response.
    """
    client = get_groq_client()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful business NLP assistant. Keep answers clear, practical, and concise."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content