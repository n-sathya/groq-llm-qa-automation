import os
import csv
from datetime import datetime
from groq import Groq
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import HallucinationMetric, FaithfulnessMetric,GEval
from dotenv import load_dotenv

load_dotenv()
groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))

correctness_metric = GEval(
    name="correctness",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    criteria='Determine whether the actual output factually aligns with and accurately represents the expected output.',
    threshold=0.7   
)

Faithfulness_metric = FaithfulnessMetric(
    threshold=0.7,
    model="gpt-4o",
    include_reason=True
)

Hallucination_metric = HallucinationMetric(
    threshold=0.5,
    model="gpt-4o",
    include_reason=True
)

data_report=[]
input_file = 'test_cases.csv'
output_file = f'Metrics_Audit {datetime.now().strftime("%d_%m_%Y-%H_%M_%S")}.csv'

with open(input_file,mode="r",encoding=None) as ifile:
    reader = csv.DictReader(ifile)
    
    for ind, row in enumerate(reader):
        index = ind + 1
        Question = row['Question']
        srcContext = [row['Context']]
        Expected_Output = row['Expected Output'] #Expected Output
        Actual_Output = groq_client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[
                {
                    'role':"system",
                    'content': f'Strictly stick to context {srcContext}'
                },
                {
                    'role':"user",
                    'content': Question
                }
            ],
            temperature=0
        ).choices[0].message.content
        testcase = LLMTestCase(
            input=Question,
            actual_output=Actual_Output,
            expected_output=Expected_Output,
            context=srcContext,
            retrieval_context=srcContext            
        )
        correctness_metric.measure(testcase)
        Faithfulness_metric.measure(testcase)
        Hallucination_metric.measure(testcase)
        data_report.append({
            "Scenario" : index,
            "Question" : Question,
            "Groq Output" : Actual_Output,
            "Expected Output" : Expected_Output,
            "Correctness Verdict" : 'PASSED' if correctness_metric.is_successful() else 'FAILED',
            "Correctness Score" : correctness_metric.score,
            "Correctness Reason" : correctness_metric.reason,
            "Faithfulness Verdict" : 'PASSED' if Faithfulness_metric.is_successful() else 'FAILED',
            "Faithfulness Score" : Faithfulness_metric.score,
            "Faithfulness Reason":Faithfulness_metric.reason,
            "Hallucination Verdict" : 'PASSED' if Hallucination_metric.is_successful() else 'FAILED',
            "Hallucination Score": Hallucination_metric.score,
            "Hallucination Reason" : Hallucination_metric.reason
        })
fieldnames = [
    "Scenario", "Question", "Groq Output", "Expected Output", 
    "Correctness Verdict", "Correctness Score","Correctness Reason",
    "Faithfulness Verdict","Faithfulness Score","Faithfulness Reason",
    "Hallucination Verdict","Hallucination Score", "Hallucination Reason"
]

print(f"📝 Exporting Master 3-Metric Matrix to: {output_file}...")
with open(output_file, mode="w", newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(data_report)
        
    
    
    
    

