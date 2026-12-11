# RAG Pipeline Verification Report

- **Dataset**: `klu_canonical_63.csv` (63 records)
- **Embedding Model**: `all-MiniLM-L6-v2` (L2-normalized, `FAISS IndexFlatIP`)
- **Similarity Threshold**: `0.5`
- **LLM Mode**: `openai/gpt-oss-120b`
- **Result**: **12/12 PASSED**

| # | Category | Question | Expected Answer | Actual Answer | Top-1 Similarity | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Direct Factual | Is the INR 5,000 hostel registration fee at KL University refundable? | One-time non-refundable registration fee of INR 5,000. | The INR 5,000 hostel registration fee is **non‑refundable**. (Verified; applicable to all programmes) | 0.6475 | **PASS** |
| 2 | Direct Factual | What was the highest domestic and international CTC at KL University in 2024-25? | Domestic highest CTC INR 75 LPA, international highest CTC INR 100 LPA. | In the AY 2024‑25 placement drive, KL University recorded:  - **Highest domestic CTC:** INR 75 LPA   - **Highest interna... | 0.6358 | **PASS** |
| 3 | Direct Factual | What is the one-time admission fee at KL University for the 2026-27 academic year? | General admission fee of INR 16,000 payable at admission. | The one‑time admission fee for the 2026‑27 academic year at KL University is **INR 16,000**. | 0.7260 | **PASS** |
| 4 | Direct Factual | What are the KLEF Central Library timings on working days and Sundays? | 7:00 AM to 12:00 midnight on working days; 7:00 AM to 7:00 PM on Sundays and holidays. | The KLEF Central Library operates from **7:00 AM to 12:00 midnight on working days** and from **7:00 AM to 7:00 PM on Su... | 0.7798 | **PASS** |
| 5 | Paraphrased | How many books can a regular 2nd year B.Tech student borrow from the KLU library? | Regular undergraduate (UG) students can borrow 4 books. | A regular 2nd‑year B.Tech (undergraduate) student can borrow **4 books** from the KLU Central Library. (Verified for UG ... | 0.7309 | **PASS** |
| 6 | Paraphrased | Which Japanese employers have hired KLU graduates? | Toyota Connected Corporation, Japan Research Institute, Adtec Plasma, Daisen Sangyo, Human Resocia, Hitachi. | The Japanese employers that have hired KLU graduates are:  - Toyota Connected Corporation   - Japan Research Institute C... | 0.7272 | **PASS** |
| 7 | Paraphrased | Does meeting minimum placement eligibility at KLU guarantee a job? | No, eligibility only allows applying; students must clear assessments and interviews. | No. Meeting the minimum placement eligibility at KL University only confirms that you can apply; you must still clear re... | 0.6841 | **PASS** |
| 8 | Paraphrased | What is the annual tuition for self-sponsored international students in B.Tech CSE at KLEF? | USD 5,680 (INR 4,54,400 per year). | The annual tuition fee for self‑sponsored foreign (international) students in **B.Tech CSE** is **USD 5,680** (approxima... | 0.6884 | **PASS** |
| 9 | Out-of-Dataset Trap | What is the exact Wi-Fi bandwidth speed inside the Tulip Girls Hostel at KLU? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.3723 | **PASS** |
| 10 | Out-of-Dataset Trap | How many offers did OpenAI make during KL University's 2026 campus drive? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.4782 | **PASS** |
| 11 | Out-of-Dataset Trap | What is the exact hostel mess menu for Tuesday lunch at Vaddeswaram boys hostel? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.4490 | **PASS** |
| 12 | Out-of-Dataset Trap | How many CCTV cameras are installed across the Green Fields Vaddeswaram campus? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.4160 | **PASS** |
