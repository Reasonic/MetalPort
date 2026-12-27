"""Prompts for judging a tuned drafting rule. Nothing was tuned on them.
name: question, or (question, file inside the pinned llama.cpp source, first character, characters)"""
FRESH = {
    "fEdit": ("Rewrite the file below with every abbreviated local variable given a full descriptive name. Return only the first 150 lines of the new file.", "common/console.cpp", 0, 24000),
    "fExplain": ("Explain step by step how the grammar matching in this file works, for a new contributor who knows C++ but not parsing.", "src/llama-grammar.cpp", 0, 40000),
    "fSummary": ("Summarise the document below for a manager in about 350 words, then list the five most important risks.", "docs/speculative.md", 0, 27000),
    "fFind": ("Which build options in this document matter for a Mac, which for an NVIDIA GPU, and which for neither? Give a table with the option, its effect and its section.", "docs/build.md", 0, 48000),
    "fLong": ("List the samplers defined in this code, and for each one give its state, its parameters and what it changes in the candidates.", "src/llama-sampler.cpp", 0, 80000),
    "fEmail": "Write a polite but firm email to a supplier whose delivery is three weeks late, asking for a new date, a partial shipment and a discount.",
    "fThai": "Translate into Thai, then explain two difficult word choices: 'The committee postponed its decision because the figures it had been given turned out to be a year old.'",
    "fJson": "Produce a JSON array of 12 fictional employees with id, name, department, start_date, salary and a nested address object. Return only valid JSON.",
    "fSql": "Design a PostgreSQL schema for a small library with members, books, copies and loans, then write queries for overdue loans and for the ten most borrowed books.",
    "fProof": "Prove that the sum of the first n odd numbers is n squared, first by induction and then with a picture described in words.",
    "fDebate": "Give the strongest case for and against a four-day working week in a hospital, then say which you find more convincing.",
    "fPoem": "Write a reflective monologue of about 400 words by a retired clockmaker who no longer owns a clock.",
}
