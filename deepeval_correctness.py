import os
import csv
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
from deepeval.test_case import LLMTestCase
from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams

load_dotenv()

groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))

correctness_metrics = GEval(
        name = "correctness",
        evaluation_params=[SingleTurnParams.EXPECTED_OUTPUT,SingleTurnParams.ACTUAL_OUTPUT],
        threshold = 0.7,
        criteria='Determine whether the actual output factually aligns with and accurately represents the expected output.'
)

csv_file = 'test_cases.csv'
output_file = f'Correctness Report {datetime.now().strftime("%y-%m-%d_%H-%M-%S")}.csv'
report_data = []
with open(csv_file,mode='r',encoding='utf-8')as file:
    reader = csv.DictReader(file)

    for index,row in enumerate(reader):
        print(f'Running Scenario : {index} \n')
        user_question = row['Question']
        source_context = [row['Context']]
        gold_std = row['Expected Output']
        print(f'User Question : {user_question} \n')
        groq_response = groq_client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[
                {
                    "role":"system",
                    'content':f'Stick to context {source_context}'
                },
                {
                    "role":"user",
                    'content':user_question
                }
            ],
            temperature=0
        ).choices[0].message.content
        print(f'Groq Response : {groq_response} \n')
        
        testcase = LLMTestCase(
            input=user_question,
            actual_output=groq_response,
            expected_output=gold_std,
            context=source_context
        )
        
        correctness_metrics.measure(testcase)
        """ print(f"📊 Verdict: {'PASSED' if correctness_metrics.is_successful() else 'FAILED'}")
        print(f"📉 Score  : {correctness_metrics.score}")
        print(f"📝 Reason : {correctness_metrics.reason}\n") """
        report_data.append({
            "Scenario" : index+1,
            "Question" : user_question,
            "Groq Output" : groq_response,
            "Expected Output" : gold_std,
            "Verdict" : 'PASSED' if correctness_metrics.is_successful() else 'FAILED',
            "Score" : correctness_metrics.score,
            "Reason" : correctness_metrics.reason
        })
fieldnames = ["Scenario", "Question", "Groq Output", "Expected Output", "Verdict", "Score", "Reason"]
with open(output_file,mode="w",newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_data)
        
            

print("🏁 Batch testing complete!")
    
    

