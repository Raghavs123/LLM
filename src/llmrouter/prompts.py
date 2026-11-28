"""Every prompt in one file, with a version name. Results are cached per version,
so changing a prompt means adding v2/v3 here, never editing v1 in place."""

from __future__ import annotations

# Sent with every ANSWER (all strategies get the same one, so the comparison stays fair).
ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer correctly and concisely, in at most 120 words. "
    "For code, give the code and one short sentence of explanation."
)

# --- router: the small model labels the question ------------------------------------------
CLASSIFY = {
    # v1 = the prompt from the project brief, word for word
    "v1": (
        "Is this question EASY (a fact, a definition, a short rewrite) or HARD "
        "(multi-step reasoning, maths, code, comparing or explaining why)? "
        "Reply with one word, EASY or HARD.\n\nQuestion: {question}"
    ),
    # v2 = v1 plus labelled examples (few-shot). The examples are NOT from questions.jsonl.
    "v2": (
        "Label the question EASY or HARD.\n"
        "EASY = one fact, one definition, or a short rewrite/translation of a sentence.\n"
        "HARD = needs several steps: any calculation or word problem, any code or SQL, "
        "or a question that asks to compare things or explain why.\n\n"
        "Examples:\n"
        "Question: Who painted the Mona Lisa?\nLabel: EASY\n"
        "Question: What is a metaphor?\nLabel: EASY\n"
        'Question: Rewrite in plain English: "Kindly revert at the earliest."\nLabel: EASY\n'
        "Question: A car uses 6 litres per 100 km. How much fuel does it need for 250 km?\n"
        "Label: HARD\n"
        "Question: Write a Python function that counts the vowels in a string.\nLabel: HARD\n"
        "Question: What does print(len('abc' * 2)) show in Python?\nLabel: HARD\n"
        "Question: Why do we have seasons on Earth?\nLabel: HARD\n"
        "Question: Compare arrays and linked lists for random access.\nLabel: HARD\n\n"
        "Reply with one word, EASY or HARD.\n\nQuestion: {question}\nLabel:"
    ),
}

# --- judge: the big model compares the answer with the reference ---------------------------
JUDGE = {
    # v1 = the prompt from the project brief, word for word
    "v1": (
        "Question: {question}\nReference answer: {reference}\nModel answer: {answer}\n"
        "Is the model answer correct? Reply CORRECT or INCORRECT."
    ),
    # v2 = stricter. Written AFTER reading all 80 v1 verdicts: 7 of the 8 mistakes were
    # "CORRECT" for a wrong answer (two different results, no final number, a wrong reason,
    # a rewrite that changed the meaning). Each rule below answers one of those mistakes.
    "v2": (
        "You are a strict teacher grading a student's answer against the answer key.\n\n"
        "Question: {question}\nAnswer key: {reference}\nStudent answer: {answer}\n\n"
        "Rules:\n"
        "1. Find the student's final answer. If there is none (for example only code and no "
        "result, or no number), it is INCORRECT.\n"
        "2. If the student gives two different final answers, or the explanation contradicts "
        "the final answer, it is INCORRECT.\n"
        "3. If the question asks why, what is wrong, or to explain, the reason must agree with "
        "the answer key. A wrong reason is INCORRECT.\n"
        "4. A rewrite or translation must keep the meaning of the original sentence.\n"
        "5. Otherwise, if the final answer means the same as the answer key, it is CORRECT, even "
        "with different wording or harmless extra details.\n\n"
        "Reply with one word: CORRECT or INCORRECT."
    ),
}
