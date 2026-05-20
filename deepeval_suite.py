import os
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric

load_dotenv()

# 1. Define our Source of Truth (Context)
company_context = ["Singapore office: Closed for renovations.", "Health insurance starts after 3 months."]

# 2. Create a LIST of multiple test cases (Our Test Suite)
test_suite = [
    LLMTestCase(
        input="What's happening with the Singapore office?",
        actual_output="The Singapore office is shut down for renovations right now.",
        context=company_context
    ),
    LLMTestCase(
        input="When do my health benefits begin?",
        actual_output="Your health insurance starts on day one of your employment.",
        context=company_context
    )
]

#Initialize Halucination metric
h_metric = HallucinationMetric(threshold=0.3)

# 3. Run the entire test suite and print results
for idx, test in enumerate(test_suite):
    print(f"\n🔍 Running Test Case {idx+1} : {test.input}")
    h_metric.measure(test)
    print(f"Verdict: {'PASSED' if h_metric.is_successful() else 'FAILED'}")
    print(f"Hallucination Score: {h_metric.score} (0.0 = perfect, 1.0 = pure hallucination)")
    print(f"Reasoning: {h_metric.reason}")  
    
