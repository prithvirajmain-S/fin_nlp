# AI Usage Declaration

## Tool used
Claude (Anthropic), an AI assistant, used during planning, coding and debugging.

## 1. Topic selection and project idea
- Used AI to explore possible topics that fit the exam brief and the time limit
  (news analysis, disaster reports, financial filings).
- Final choice (2025–2026 SEC filings of Tesla, NVIDIA, Apple) was made by me,
  because the data is public, recent and contains natural differences between reports.
- AI helped map the exam requirements (Sections A–G) to a project plan.

## 2. Code generation
- AI generated the first version of the code: data download, document processing,
  BM25, retrieval, router, multi-step decomposition, verification, contradiction
  analysis, evaluation scripts and the Streamlit app.
- I ran every step on the real data, read each module, and changed the
  configuration based on my own experiment results (Step 6).

## 3. Error analysis and debugging
- I ran the evaluation, collected the failures (`results/failures.csv`) and used AI
  to analyse them.
- Problems found and fixed together:
  - fiscal-year questions treated as quarter questions
  - change amounts ("revenue increased $440 million") read as totals
  - prior-year table columns ignored
  - unit error (millions read as thousands for Apple)
  - macOS crash (OpenMP library conflict) and iCloud file timeouts
- Result: Result: accuracy improved from 0.44 (first version) to 0.81 (final).

## 4. Report and understanding
- AI drafted the report structure and explained concepts in simple terms to help
  me understand and present the project.
- All numbers in the report come from my own runs (`results/`).

## My own verification
- Ran all steps myself and checked the outputs.
- Checked 15 reference answers by hand against the original SEC filings
  (`eval/test_review.csv`).
- Reviewed the code and results; I take responsibility for the submission.