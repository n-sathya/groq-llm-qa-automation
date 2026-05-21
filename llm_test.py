from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
key = os.getenv("GROQ_API_KEY")

# 1. Initialize the Client
client = Groq(api_key=key)

# 2. Send a "Prompt" to the Model
completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": "Tell me a short 2-line story about a robot learning to feel."
        }
    ]
)

# 3. Print the Response to your Console
print(completion.choices[0].message.content)