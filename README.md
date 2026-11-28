# Study Assistant (RAG chatbot)

A chatbot that answers questions **only from the documents you give it** and shows the **page number** for every answer. If the answer isn't in the document, it says so instead of guessing.

I built it to learn how to make AI answers reliable, and I tested it on two very different PDFs: an AI overview report and a bank regulator's policy document.

![Study Assistant screenshot](screenshots/demo.png)

## What it does

- Reads PDF or TXT files and answers questions about them in plain language
- Cites the source file and page, e.g. *Sources: PD_Basic_Banking_Services.pdf (p. 7)*
- Refuses to answer when the document doesn't contain the answer
- Works with typos and everyday wording in the question
- Upload your own documents in the sidebar, or use the sample folder

## How it works (simple version)

1. **Read** each PDF page by page and clean out junk text.
2. **Split** the text into small chunks and turn each chunk into numbers (an "embedding") so similar meanings can be found.
3. **Search:** when you ask a question, find the 6 most relevant chunks.
4. **Answer:** send only those chunks to the AI model, with strict instructions to answer from them and nothing else.
5. **Cite:** show which pages the best matches came from.

**Tech:** Python, Streamlit, LlamaIndex, Google Gemini (Flash Lite) for answers, a local embedding model (`BAAI/bge-small-en-v1.5`), pypdf.

## How I tested it

I wrote a test script (`evaluate.py`) that asks a list of questions and checks the answers automatically. Answerable questions must contain the expected keywords. "Trap" questions, which sound like they're in the document but aren't, must be refused.

The test sets include direct questions, paraphrased questions, questions that need several facts, questions with typos, and trap questions.

| Document | Questions | Result |
|---|---|---|
| AI overview report (WTTC, 2024) | 53 | **52/53.** The one miss is explained below (the model refused although the search found the right text) |
| BNM *Basic Banking Services* policy document | 26 | **25/26** on the first run, **26/26** after the fixes below |

Refusing trap questions: **100%** on both documents.

Honest note: some of the final scores come from correcting my own tests (keywords that were too strict, a refusal check that only accepted one exact phrase). The real changes to the chatbot are listed in the log below. The model's answers also vary slightly between runs, so a score can move by a question or two.

## What went wrong and how I fixed it

| Problem | Cause | Fix |
|---|---|---|
| Almost every answer was "I couldn't find that" | The PDF contained hidden junk data (about 8.6 million characters instead of about 100,000), which polluted the search | Read the PDF page by page and filter out junk lines before indexing |
| Rate-limit errors (429) while building the index and testing | The free API tier has small per-minute and per-day limits | Local embeddings (no quota), cached answers, slower request pacing, and a lighter model with a bigger free allowance |
| A fact that crossed a page break was missed (BNM, section 11.7) | Each page was indexed on its own, so the paragraph was cut in half | Each page also carries the first 500 characters of the next page |
| Sending more chunks to the model (6 to 10) did not help | The right text wasn't the problem. It made answers wordier | Kept 6 chunks (this experiment is in the history on purpose) |
| One WTTC question ("why are AI systems called black boxes?") fails | The search finds the right text, but the answering model is overly cautious and says "I couldn't find that" | Left as is on purpose. I prefer a bot that sometimes refuses over one that sometimes guesses |

## Limitations

- Each question is answered on its own. It doesn't remember earlier questions in the chat.
- Scanned PDFs (images of text) are not supported. The PDF needs real text.
- The page number shown is where the matching text starts, so it can be off by one when a passage crosses a page break.
- The bot can be too cautious and refuse a question whose answer is in the document.
- Answers vary slightly between runs, so test scores can move by a question or two.
- Always check the cited page. This is a demo, not a replacement for reading the source.
- The free API tier has limits, so heavy use can hit a quota message.

## Run it yourself

1. Clone the repo and create a virtual environment:
   ```
   git clone https://github.com/InsyirahIshak/study-assistant-rag.git
   cd study-assistant-rag
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Get a free API key from [Google AI Studio](https://aistudio.google.com) and create a file called `.env` containing:
   ```
   GOOGLE_API_KEY=your_key_here
   ```
3. Add a PDF: either put it in a folder called `docs/`, or upload it in the app's sidebar.
4. Start the app:
   ```
   streamlit run app.py
   ```

### Run the tests

```
python evaluate.py          # uses docs/ and test_questions.json
python evaluate.py bnm      # uses docs_bnm/ and test_questions_bnm.json
```

If your model name differs, change `LLM_MODEL` at the top of `app.py` and `evaluate.py`.

## Documents used for testing

The PDFs are **not** included in this repo. Download them from the original sources:

- *Introduction to AI* (WTTC, 2024): https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/final/en-us/microsoft-brand/documents/2024-wttc-introduction-to-ai.pdf
- *Basic Banking Services* policy document (BNM/RH/PD 028-138, issued 28 March 2025): available on the Bank Negara Malaysia website.

## Project files

```
app.py                   the chatbot (Streamlit)
evaluate.py              automatic accuracy tests
debug_retrieval.py       shows what the search finds for a question
test_questions.json      53 test questions (AI report)
test_questions_bnm.json  26 test questions (BNM policy)
requirements.txt         packages to install
```

## Disclaimer

This is a personal learning project. It is **not affiliated with or endorsed by Bank Negara Malaysia, WTTC or Microsoft**, and it is not financial or legal advice. Always check the cited page in the original document.
