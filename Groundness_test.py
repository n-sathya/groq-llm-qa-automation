import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=key)

secret_document = """
The company 'Alpha-Tech' holiday policy:
- Employees get 25 days of leave.
- Working from home is allowed on Tuesdays and Thursdays.
- Bonuses are paid on the 15th of December.
"""

user_question = "When do I get my bonus and how many days of leave do I have in a year?"

completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role":"system",
            "content": f"You are a helpful assistant. Use ONLY this context: {secret_document}"            
        },
        {
            "role":"user",
            "content":user_question
        }
    ],
    temperature=0
)

ai_answer = completion.choices[0].message.content

faithfulness_prompt = f"""
Evaluate if the AI Answer is 'Faithful' to the Context.
CONTEXT: "{secret_document}"
AI ANSWER: "{ai_answer}"

CRITERIA:
1. HALLUCINATION CHECK: Does the AI answer mention facts NOT in the context? (If yes, score 0).
2. RELEVANCY CHECK: Did the AI answer the user's specific question using the context?
3. NEGATIVE SPACE: Do NOT penalize the AI for omitting parts of the context that the user did not ask about.

Output:
SCORE: [0 to 10]
REASON: [Explain if information was added or if the answer is purely derived from context]
"""

judge_call = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role":"user",
            "content": faithfulness_prompt
        }
    ],
    temperature=0
)

verdict = judge_call.choices[0].message.content

print(f"AI Answer: {ai_answer}")
print(f"\n--- RAG AUDIT ---")
print(verdict)