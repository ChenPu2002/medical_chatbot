"""API model for OpenAI chat completions."""
import os
import openai
from dotenv import load_dotenv

load_dotenv('.env')

# Created lazily so that importing this module (and running the offline
# Tree mode) works without an OpenAI key; the new SDK raises at client
# construction time when credentials are missing.
client = None

# gpt-3.5-turbo is retired; make the model configurable via .env
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _get_client():
    """Create the OpenAI client on first actual API call."""
    global client
    if client is None:
        client = openai.OpenAI()
    return client


def get_response(user_input, conversation_history, prompt_text):
    """Get response from OpenAI API."""
    # Note: prompt_text is currently unused but kept for API compatibility
    _ = prompt_text
    message = conversation_history + [{"role": "user", "content": user_input}]
    prompt = {
        "model": MODEL,
        "messages": message,
        "max_tokens": 150,
        "temperature": 0.7,  # Lower temperature to reduce randomness
        "frequency_penalty": 0.8,  # Penalize new topics to focus on discussion
        "presence_penalty": 0.8,  # Encourage taking the lead in conversation
        "stop": [" Human:", " AI:"],  # Use stopping conditions to manage output
    }

    completion = _get_client().chat.completions.create(**prompt)
    response = completion.choices[0].message.content
    conversation_history.append({"role": "assistant", "content": response})
    return response, conversation_history
