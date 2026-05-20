import os
import csv
from groq import Groq
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric

load_dotenv

grok_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
metric = HallucinationMetric(threshold=0.3)
csv_file_path = "test_cases.csv"
print(f"📂 Reading test cases from {csv_file_path}...\n")

with open(csv_file_path, mode="r",encoding="utf-8") as file:
    reader = csv.DictReader(file)
    for index, row in enumerate(reader):
        print(f"🎬 --- processing row #{index + 1} ---")
        user_question = row["Question"]
        source_context = [row["Context"]]
        print(f"❓ Question: {user_question}")
        groq_response = grok_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role":"system",
                    "content":f"Use ONLY this context: {source_context}. If not found, say I don't know."
                },
                {
                    "role":"user",
                    "content":user_question
                }
            ],
            temperature=0
        ).choices[0].message.content
        print(f"❓ Groq Response: {groq_response}")
        
        test_case = LLMTestCase(
            input = user_question,
            actual_output=groq_response,
            context=source_context
        )
        metric.measure(test_case)
        print(f"📊 Verdict: {'PASSED' if metric.is_successful() else 'FAILED'}")
        print(f"📉 Score  : {metric.score}")
        print(f"📝 Reason : {metric.reason}\n")
print("🏁 Batch testing complete!")
    