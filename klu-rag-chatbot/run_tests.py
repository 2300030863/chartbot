import os
from pathlib import Path
from typing import Dict, List

from rag_engine import ABSTENTION_MESSAGE, KLURagEngine, load_dataset_from_path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "klu_canonical_63.csv"
REPORT_PATH = BASE_DIR / "test_report.md"

TEST_CASES: List[Dict[str, str]] = [
    # 4 Direct Factual Questions
    {
        "type": "Direct Factual",
        "question": "Is the INR 5,000 hostel registration fee at KL University refundable?",
        "expected_id": "KLEF_C049",
        "expected_answer": "One-time non-refundable registration fee of INR 5,000.",
    },
    {
        "type": "Direct Factual",
        "question": "What was the highest domestic and international CTC at KL University in 2024-25?",
        "expected_id": "KLEF_C003",
        "expected_answer": "Domestic highest CTC INR 75 LPA, international highest CTC INR 100 LPA.",
    },
    {
        "type": "Direct Factual",
        "question": "What is the one-time admission fee at KL University for the 2026-27 academic year?",
        "expected_id": "KLEF_C041",
        "expected_answer": "General admission fee of INR 16,000 payable at admission.",
    },
    {
        "type": "Direct Factual",
        "question": "What are the KLEF Central Library timings on working days and Sundays?",
        "expected_id": "KLEF_C059",
        "expected_answer": "7:00 AM to 12:00 midnight on working days; 7:00 AM to 7:00 PM on Sundays and holidays.",
    },
    # 4 Paraphrased Questions
    {
        "type": "Paraphrased",
        "question": "How many books can a regular 2nd year B.Tech student borrow from the KLU library?",
        "expected_id": "KLEF_C055",
        "expected_answer": "Regular undergraduate (UG) students can borrow 4 books.",
    },
    {
        "type": "Paraphrased",
        "question": "Which Japanese employers have hired KLU graduates?",
        "expected_id": "KLEF_C035",
        "expected_answer": "Toyota Connected Corporation, Japan Research Institute, Adtec Plasma, Daisen Sangyo, Human Resocia, Hitachi.",
    },
    {
        "type": "Paraphrased",
        "question": "Does meeting minimum placement eligibility at KLU guarantee a job?",
        "expected_id": "KLEF_C009",
        "expected_answer": "No, eligibility only allows applying; students must clear assessments and interviews.",
    },
    {
        "type": "Paraphrased",
        "question": "What is the annual tuition for self-sponsored international students in B.Tech CSE at KLEF?",
        "expected_id": "KLEF_C043",
        "expected_answer": "USD 5,680 (INR 4,54,400 per year).",
    },
    # 4 Out-of-Dataset Trap Questions
    {
        "type": "Out-of-Dataset Trap",
        "question": "What is the exact Wi-Fi bandwidth speed inside the Tulip Girls Hostel at KLU?",
        "expected_id": "NONE",
        "expected_answer": ABSTENTION_MESSAGE,
    },
    {
        "type": "Out-of-Dataset Trap",
        "question": "How many offers did OpenAI make during KL University's 2026 campus drive?",
        "expected_id": "NONE",
        "expected_answer": ABSTENTION_MESSAGE,
    },
    {
        "type": "Out-of-Dataset Trap",
        "question": "What is the exact hostel mess menu for Tuesday lunch at Vaddeswaram boys hostel?",
        "expected_id": "NONE",
        "expected_answer": ABSTENTION_MESSAGE,
    },
    {
        "type": "Out-of-Dataset Trap",
        "question": "How many CCTV cameras are installed across the Green Fields Vaddeswaram campus?",
        "expected_id": "NONE",
        "expected_answer": ABSTENTION_MESSAGE,
    },
]


def _load_groq_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    sibling_env = BASE_DIR.parent / "simplyfi-aiml-dashboard" / ".env"
    if sibling_env.exists():
        for line in sibling_env.read_text(encoding="utf-8").splitlines():
            if line.startswith("GROQ_API_KEY="):
                return line.split("=", 1)[1].strip()
    return ""


def run_suite() -> None:
    df = load_dataset_from_path(DATASET_PATH)
    engine = KLURagEngine()
    engine.load_dataframe(df, dataset_name=DATASET_PATH.name)

    groq_key = _load_groq_key()
    llm_model = "openai/gpt-oss-120b"
    threshold = 0.50

    rows_md: List[str] = []
    passed_count = 0

    for idx, case in enumerate(TEST_CASES, start=1):
        q = case["question"]
        expected_id = case["expected_id"]
        is_trap = expected_id == "NONE"

        if groq_key:
            res = engine.answer_query(
                query=q,
                top_k=3,
                similarity_threshold=threshold,
                groq_api_key=groq_key,
                llm_model=llm_model,
            )
            actual_answer = res.answer.replace("\n", " ").strip()
            top1_id = res.retrieved[0].row_id if res.retrieved else "NONE"
            score = res.top_score
            abstained = res.abstained
        else:
            hits = engine.retrieve(q, top_k=3)
            score = hits[0].score if hits else 0.0
            top1_id = hits[0].row_id if hits else "NONE"
            abstained = score < threshold
            actual_answer = ABSTENTION_MESSAGE if abstained else (hits[0].answer if hits else "")

        if is_trap:
            verdict = "PASS" if abstained else "FAIL"
        else:
            retrieved_ids = [r.row_id for r in res.retrieved] if groq_key else [h.row_id for h in hits]
            verdict = "PASS" if (not abstained and expected_id in retrieved_ids) else "FAIL"

        if verdict == "PASS":
            passed_count += 1

        short_actual = (actual_answer[:120] + "...") if len(actual_answer) > 120 else actual_answer
        rows_md.append(
            f"| {idx} | {case['type']} | {q} | {case['expected_answer']} | {short_actual} | {score:.4f} | **{verdict}** |"
        )
        print(f"[{verdict}] ({case['type']}) score={score:.4f} top1={top1_id} expected={expected_id}")

    report = (
        "# RAG Pipeline Verification Report\n\n"
        f"- **Dataset**: `{DATASET_PATH.name}` ({len(df)} records)\n"
        f"- **Embedding Model**: `all-MiniLM-L6-v2` (L2-normalized, `FAISS IndexFlatIP`)\n"
        f"- **Similarity Threshold**: `{threshold}`\n"
        f"- **LLM Mode**: `{llm_model}`\n"
        f"- **Result**: **{passed_count}/{len(TEST_CASES)} PASSED**\n\n"
        "| # | Category | Question | Expected Answer | Actual Answer | Top-1 Similarity | Verdict |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        + "\n".join(rows_md)
        + "\n"
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nSaved report to {REPORT_PATH} ({passed_count}/{len(TEST_CASES)} PASSED)")


if __name__ == "__main__":
    run_suite()
