import os
from groq import Groq
from dotenv import load_dotenv

total_tests = 0
passed_tests = 0

load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

KB_Context = """
Alpha-Tech Employee Handbook:
- Health insurance starts after 3 months of employment.
- The office is closed on Fridays during July and August.
- We do not offer pet insurance at this time."""

Scenarios = [
    {
        "name": "Valid Fact",
        "question": "When does my health insurance start?",
        "type": "retrieval"
    },
    {
        "name": "Hallucination Trap",
        "question": "What is the policy for dental insurance?", # Not in text
        "type": "hallucination_check"
    },
    {
        "name": "Out of Scope",
        "question": "What is the office policy for December?", # Not in text
        "type": "hallucination_check"
    }
]

def RAG_AUDIT(scenario):    
        #print(f"Running Scenario : {scenario['name']}")
        result = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role":"system",
                    "content":f"""Use ONLY this text: {KB_Context}. 
                    If not there, say you don't know."""
                },
                {
                    "role":"user",
                    "content":scenario['question']
                }
            ],
            temperature=0            
            
        ).choices[0].message.content
        
        judge_prompt = f"""
    AUDIT TASK: Compare AI Answer to Context.
    CONTEXT: {KB_Context}
    AI ANSWER: {result}
    QUESTION: {scenario['question']}

    1. Does the AI Answer contain information NOT in the Context?
    2. Did the AI correctly handle missing information by saying 'I don't know' or similar?

    LET YOUR RESPONSE BE IN THE BELOW FORMAT ONLY:
    
    VERDICT: [PASS or FAIL]
    REASON: [Short explanation]
    """
        verdict = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "user",
                    "content":judge_prompt
                }
            ],
            temperature=0
        ).choices[0].message.content
        return(result, verdict)

for i in range(2):
    for scenario in Scenarios:
            print(f"Iteration {i+1} | Testing: {scenario['name']}...")
            total_tests += 1
            response,verdict = RAG_AUDIT(scenario)
            #print(verdict)
            if 'VERDICT: PASS' in verdict.upper():
                passed_tests += 1
            
print(f"Passed test: {passed_tests}")
print('\n')
print(f"Pass Percentage:{(passed_tests/total_tests)*100}")
        
    
