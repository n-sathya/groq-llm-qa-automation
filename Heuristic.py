import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=key)
user_prompt = """Give me 3 detailed bullet points on how to start LLM testing. 
Explain each point in depth so that the response is professional and 
thorough. You must use at least 80 words in total. Mention specific 
QA metrics, data evaluation, and model validation"""
completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role":"user",
            "content":user_prompt
        }
          
    ],
    temperature=0
    
)
response_text = completion.choices[0].message.content
print(response_text)
word_count = len(response_text.split())
if (word_count < 50 or word_count > 100):
    print(f'Response count {word_count}  donot match')
else:
    print(f'Response count {word_count} matches')
if 'CLLT' in response_text:
    print('Response is incorrect')
else:
    print('Response is correct')


judge_prompt = f"""
    Review the following AI response for professional tone and technical accuracy.
    Response: "{response_text}"

    Criteria:
    - Is it professional?
    - Is it about QA testing?
    - Is it helpful?

    Answer ONLY with 'PASS' or 'FAIL'.
    """
judge_completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role":"user",
            "content":judge_prompt
        }
    ]
    
)
verdict = judge_completion.choices[0].message.content.strip().upper()
print(f"DEBUG: Word Count is {word_count}")


key_words = ["data", "qa", "metric", "model", "eval"]
found_words = [word for word in key_words if word in response_text.lower()]
print(f"DEBUG: Keywords found: {found_words} (Count: {len(found_words)})")
assert len(found_words) >= 3, f"correct response is not given."
assert 50 <= word_count <= 100, f"Response is too short or lengthy"
print(verdict)