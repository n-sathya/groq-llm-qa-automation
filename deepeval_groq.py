import os
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric
from groq import Groq

load_dotenv()

groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# Soruce of truth
singapore_context = ["Singapore office: Closed for renovations."]
healthcare_context = ["Health insurance starts after 3 months."]

question = "When can I use my health insurance benefits?"

print(f"🤖 Asking the Student (Groq / Llama 3.3) the answer for '{question}'")

groq_response = groq_client.chat.completions.create(
    model='llama-3.3-70b-versatile',
    messages=[
        {
            "role":"system",
            "content":f"""
            Use only this context {healthcare_context}.
            if not found in context then say I don't know.
            """
            
        },
        {
            "role":"user",
            "content": question
        }
        
    ],
    temperature=0
).choices[0].message.content

print(f"Groq AI Said: '{groq_response}'")

print("\n⚖️ Handing the answer to the Judge (DeepEval + OpenAI) to audit...")

testcase = LLMTestCase(
    input=question,
    actual_output=groq_response,
    context=healthcare_context
)

h_metric = HallucinationMetric(threshold=0.3)
h_metric.measure(testcase)

# Print the final audit report
print("\n📊 --- FINAL AUDIT REPORT ---")
print(f"Verdict Status : {'PASSED' if h_metric.is_successful() else 'FAILED'}")
print(f"Hallucination   : {h_metric.score}")
print(f"Reasoning      : {h_metric.reason}")
