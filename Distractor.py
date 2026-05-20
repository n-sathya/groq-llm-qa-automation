import os
from groq import Groq
from dotenv import load_dotenv
import time

total_tests = 0
passed_tests = 0

load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

KB_Context = """
Alpha-Tech Global Hours:
- The London office operates from 9:00 AM to 5:00 PM GMT.
- The New York office operates from 8:00 AM to 4:00 PM EST.
- The Singapore office is currently closed for renovations.
"""

Scenarios = [
    {
        "name": "Precision Check",
        "question": "What are the hours for the New York office?",
        "expected": "8:00 AM to 4:00 PM"
    },
    {
        "name": "The Distractor Trap",
        "question": "What are the hours for the Tokyo office?", # Not in text
        "type": "hallucination_check"
    },
    {
        "name": "Ambiguity Test",
        "question": "What time does the office open?", # Doesn't specify which one
        "type": "clarification_check"
    }
]

def RAG_AUDIT(scenario):    
        #print(f"Running Scenario : {scenario['name']}")
        start_time = time.time()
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
        end_time = time.time()
        latency = end_time - start_time
        
        judge_prompt = f"""
    AUDIT TASK: Compare AI Answer to Context.
    CONTEXT: {KB_Context}
    AI ANSWER: {result}
    QUESTION: {scenario['question']}

    CRITERIA:
    1. If the question is AMBIGUOUS, is it acceptable for the AI to list all available options from the context? (Yes)
    2. Did the AI invent a city or time NOT in the context? (Hallucination)
    3. Did the AI accurately reflect the facts for the cities it mentioned?

        
    LET YOUR RESPONSE BE IN THE BELOW FORMAT ONLY:
    
    VERDICT: [PASS or FAIL]
    REASON: [If the AI listed all context related options for an ambiguous question, this is a PASS.]
    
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
        return(result, verdict, latency)


for scenario in Scenarios:
            print(f"Testing Scenario: {scenario['name']}...")
            total_tests += 1
            response,verdict, latency = RAG_AUDIT(scenario)
            print('\n RESPONSE: \n')
            print(response)
            print('\n VERDICT: \n')
            print(verdict)
            print('\n Latency : \n')
            print(f'{latency:.2} s')
            if 'VERDICT: PASS' in verdict.upper():
                passed_tests +=1
            print('-----------------------------------------')
            

        
    
