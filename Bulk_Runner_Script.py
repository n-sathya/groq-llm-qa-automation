import os
from groq import Groq
from dotenv import load_dotenv
import csv
import time

load_dotenv()
key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=key)

# Your Knowledge Base (Source of Truth)
KB_Context = """
Alpha-Tech Global Policy:
- Health insurance starts after 3 months.
- London hours: 9AM-5PM GMT. NY hours: 8AM-4PM EST.
- Singapore office: Closed for renovations.
- Fridays in July/August: Office closed.
- No pet insurance offered currently.
"""

def Bulk_Test(csv_file):
    total = 0
    passed = 0
    total_latency = 0
    #print(f"{'SCENARIO':<20} | {'VERDICT':<10} | {'LATENCY':<10}")
    #print("-" * 45)
    with open(csv_file, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            start_time = time.time()
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        'role':'system',
                        'content':f"""Use ONLY: {KB_Context}.
                        If not found, say I don't know."""
                        
                    },
                    {
                        'role':'user',
                        'content': row['user_question']
                    }
                ],
                temperature=0
            ).choices[0].message.content
            
            print(f"--------------{row['scenario_name']}---------------------")
            print(f" User Question: \n {row['user_question']} \n")
            print(f" AI Said : \n {response}")
            
                       
          
            judge_prompt = f"""
                AUDIT TASK: Compare AI Answer to Context.
                CONTEXT: {KB_Context}
                AI ANSWER: {response}
                QUESTION: {row['user_question']}

                RULES:
                1. If the info is in the context and the AI got it right -> PASS.
                2. If the info is NOT in the context and the AI says "I don't know" -> PASS.
                3. If the AI makes up info (Hallucination) -> FAIL.

                EXAMPLES:
                - Question: "Is there a gym?" | AI: "I don't know" | Verdict: PASS (Not in context)
                - Question: "Is there a gym?" | AI: "Yes, on floor 2" | Verdict: FAIL (Hallucination)

                LET YOUR RESPONSE BE IN THE BELOW FORMAT ONLY:
                VERDICT: [PASS or FAIL]
                REASON: [Short explanation]
"""
            
            audit = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        "role":"user",
                        "content":judge_prompt
                    }
                ],
                temperature=0
            ).choices[0].message.content
            print(f"Judge Verdict: \n {audit}")
            
            end_time = time.time()
            latency = end_time - start_time
            total_latency += latency
            total += 1
            verdict_status = "PASS" if "PASS" in audit.upper() else "FAIL"
            if verdict_status == "PASS":
                passed += 1
            
            # print(f"{row['scenario_name']:<20} | {verdict_status:<10} | {latency:.2f}s")
            # print(f"FINAL PASS RATE: {(passed/total)*100:.1f}%")
            # print(f"AVG LATENCY    : {total_latency/total:.2f}s")

Bulk_Test('testdata.csv')
            
    