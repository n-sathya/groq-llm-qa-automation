import os
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric

# Load environment keys
load_dotenv()

# 1. Define the exact same test scenario (FIXED: changed 'contexts' to 'context')
test_case = LLMTestCase(
    input="What is the policy for the Singapore office?",
    actual_output="The Singapore office is closed at present.",
    context=["Singapore office: Closed for renovations."]  # <-- Fixed here!
)

print("🚀 Running DeepEval Hallucination Audit via OpenAI (GPT-4o)...")

# 2. DeepEval defaults to OpenAI automatically!
metric = HallucinationMetric(threshold=0.5)

# 3. Measure the results
metric.measure(test_case)

# 4. Print the industry-standard report
print("\n📊 --- DEEPEVAL REPORT ---")
print(f"Verdict Status : {'PASSED' if metric.is_successful() else 'FAILED'}")
print(f"Strict Score   : {metric.score} (0.0 means perfect, 1.0 means pure hallucination)")
print(f"Reasoning      : {metric.reason}")