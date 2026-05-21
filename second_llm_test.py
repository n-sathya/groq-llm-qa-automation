from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role":"system",
            "content":"You are a Software QA Mentor who give clear career guidance."
        },
        {
            "role":"user",
            "content":"I am a manual tester. I want to become LLM tester and land a high paying job."   
        }
    ]
)
print(completion.choices[0].message.content)