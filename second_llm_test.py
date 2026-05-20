from groq import Groq
client = Groq(api_key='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')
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