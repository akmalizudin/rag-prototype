"""Asks the real model questions with known answers. Needs Ollama. Run: uv run python evaluate.py"""

import time

from main import Question, ask

# (question, any of these in the answer counts as correct, page it is on; None = the handbook does not say)
CASES = [
    ("How many days of annual leave do new staff get?", ["14", "fourteen"], 2),
    ("When does the Shah Alam branch open on Saturday?", ["8:30", "8.30"], 1),
    ("Who approves a refund above RM50?", ["shift lead"], 3),
    ("What do I do if the milk fridge is warmer than 5 degrees?", ["throw", "discard"], 3),
    ("How long is probation?", ["three months", "3 months"], 2),
    ("What is the dental allowance?", ["does not say", "not say", "not mention", "not contain"], None),
]

if __name__ == "__main__":
    passed = 0
    for question, accepted, page in CASES:
        start = time.perf_counter()
        result = ask(Question(question=question))
        ok = any(a in result.answer.lower() for a in accepted) and (page is None or page in result.pages)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {time.perf_counter() - start:5.1f}s  {question}\n     {result.answer}  (pages {result.pages})")
    print(f"{passed}/{len(CASES)} correct")
