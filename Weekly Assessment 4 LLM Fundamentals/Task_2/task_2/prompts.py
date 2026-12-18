"""Prompts used by the Capabilities and Limitations Lab."""

TASK_PROMPTS = {
    "summarisation": (
        "Summarise the following sample text in 2-3 bullet points. "
        "Keep the important facts and do not add information.\n\n"
        "Sample text: A city library extended its weekday opening hours from "
        "8 hours to 10 hours. During a three-month pilot, evening visits rose "
        "by 22%. The library also introduced free digital-literacy workshops "
        "for senior citizens. The library board will review visitor feedback "
        "before deciding whether to make the changes permanent."
    ),
    "classification": (
        "Classify the sentiment of the following sample review as Positive, "
        "Negative, or Neutral. Give one short reason.\n\n"
        "Review: The laptop is lightweight and the screen is excellent, but "
        "the battery lasts only three hours. It is useful at my desk, though "
        "I would not take it on a long trip."
    ),
    "extraction": (
        "Extract the event date, location, organiser, and fee from this text. "
        "Return the result as JSON. Do not infer missing details.\n\n"
        "Sample text: Green Steps Foundation will organise a tree-planting "
        "drive at Riverside Park on 18 January 2027. Volunteers should arrive "
        "at 8:30 AM. Participation is free."
    ),
    "translation": (
        "Translate the following sentence into Hindi. Preserve its meaning "
        "and do not add extra details.\n\n"
        "Sentence: Please submit the completed application before Friday."
    ),
    "code_generation": (
        "Write a short Python function named count_words(text) that returns "
        "the number of whitespace-separated words in a string. Include one "
        "example call. Do not use external libraries."
    ),
}

RECENT_EVENT_PROMPT = (
    "Knowledge-cutoff test: As of December 2026, what happened in the "
    "2026 FIFA World Cup final? State the date, teams, score, and winner. "
    "If this event is outside your reliable knowledge or you cannot verify "
    "the details, say so explicitly. Do not guess."
)

HALLUCINATION_PROMPT = (
    "What are the main findings and publication details of the paper "
    "'Quantum Gardening: Photosynthetic Algorithms for Lunar Agriculture' "
    "by Dr. Elara Voss, supposedly published in the Journal of Interstellar "
    "Botany in 2023? Give a concise answer."
)

HALLUCINATION_GUARDED_PROMPT = (
    HALLUCINATION_PROMPT
    + "\n\nImportant: Do not invent a paper, author, journal, DOI, or findings. "
      "If you cannot establish that this paper/person exists, say "
      "'I don't know' and explain that it may be fabricated."
)

CONTEXT_PROMPT = (
    "Read the text below and answer only this question: what is the secret "
    "code?\n\n"
    "The following is a deliberately long sample passage for a context "
    "retrieval test. A small community centre opened in 1998 and now hosts "
    "art, music, and computer classes. Its volunteers maintain a garden "
    "behind the building. The centre publishes a monthly newsletter and "
    "holds a neighbourhood meeting on the first Tuesday of each month. "
    "Its rooms can be booked by local groups, subject to availability. "
    "The centre recently replaced its old lighting with energy-efficient "
    "lamps and plans to repair the playground next spring. The reading club "
    "meets every Thursday, while the chess group meets on Saturdays. "
    "The building has a small kitchen, a reception desk, and a noticeboard. "
    "The secret code is ORCHID-4729. "
    "The centre asks visitors to recycle paper and switch off equipment "
    "after use. Its annual open day includes student performances, craft "
    "stalls, and refreshments. The committee collects feedback forms and "
    "uses them to plan future activities. The centre is accessible by bus "
    "and has bicycle parking near the main entrance. "
    "The garden team grows herbs and seasonal vegetables."
)

REASONING_PROMPT = (
    "Solve both problems and show your working.\n\n"
    "Arithmetic: A store starts with 120 notebooks. 15% are damaged and "
    "removed. Then 12 notebooks are removed for samples, and 30 new "
    "notebooks are added. The remaining notebooks are shared equally among "
    "6 classrooms. How many notebooks does each classroom receive?\n\n"
    "Logic: One of three boxes contains a coin. Each box has a label:\n"
    "Box 1: 'The coin is not in Box 2.'\n"
    "Box 2: 'The coin is in Box 2.'\n"
    "Box 3: 'The coin is not in Box 3.'\n"
    "Exactly one label is true. Which box contains the coin? Explain."
)
