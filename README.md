# HDLR: Hallucination Detection in LLM Responses

HDLR is a lightweight factual verification pipeline for checking whether an LLM-generated response is grounded in external evidence. The current implementation uses:

- `Groq` for response generation
- `Wikipedia` for retrieval
- `BART-large-MNLI` for claim-level natural language inference
- `Streamlit` for the frontend

The project is designed to answer a query, extract factual claims from the response, retrieve supporting evidence, classify each claim as `entailment`, `neutral`, or `contradiction`, and then compute an overall verdict such as `factually correct`, `mostly correct`, or `hallucinated`.

## Objective

Large language models can produce fluent but inaccurate text. This project aims to detect such hallucinations by breaking an answer into claims and checking those claims against an external knowledge source.

The core idea is:

1. Generate or accept a response.
2. Extract atomic factual claims from the response.
3. Retrieve evidence relevant to each claim.
4. Use NLI to determine whether the evidence supports, contradicts, or fails to verify the claim.
5. Aggregate claim-level labels into a final response-level score and verdict.

## Project Structure

```text
HDLR/
|-- app.py
|-- main.py
|-- config.py
|-- requirements.txt
|-- README.md
|-- generation/
|   `-- llm_generator.py
|-- claims/
|   `-- claim_extractor.py
|-- retrieval/
|   `-- wiki_retriever.py
|-- verification/
|   |-- evidence_retriever.py
|   `-- nli_model.py
`-- scoring/
    `-- scorer.py
```

## Methodology

### 1. Response Generation

File: [generation/llm_generator.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/generation/llm_generator.py:1)

If no manual override is provided, the system generates a response using the Groq API. The prompt asks for factual prose and avoids headings or bullets so the answer is easier to split into declarative claims.

Why this matters:

- hallucination detection is more meaningful when claims are explicit
- prose responses are easier to sentence-tokenize
- moderate temperature keeps outputs varied enough to expose hallucinations

### 2. Claim Extraction

File: [claims/claim_extractor.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/claims/claim_extractor.py:1)

The generated response is split into sentences using `nltk.sent_tokenize`. The extractor then filters out:

- headings and markdown fragments
- very short snippets
- incomplete phrases
- questions
- obviously noisy fragments

The remaining sentences are treated as factual claims.

This is a sentence-level claim extractor rather than a full semantic proposition parser, so one sentence may still contain multiple facts.

### 3. Entity Detection

File: [main.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/main.py:1)

The pipeline attempts to detect the main entity from the user query. For override mode, it re-detects the entity from the overridden response text so retrieval follows the pasted content instead of the original query.

This is important because:

- if the query is about `Narendra Modi` but the override text is about `Albert Einstein`, the backend should verify Einstein claims using Einstein-focused retrieval
- this prevents mismatch between the visible response and the hidden retrieval target

### 4. Retrieval

Files:

- [retrieval/wiki_retriever.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/retrieval/wiki_retriever.py:1)
- [verification/evidence_retriever.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/verification/evidence_retriever.py:1)

Retrieval is performed in two stages.

#### 4.1 Wikipedia Search

The system searches Wikipedia using:

- the main entity
- a claim-informed query built from the entity and important claim keywords
- the full claim as a fallback

The retriever selects a page from the search results and returns page text truncated to a configurable character limit.

#### 4.2 Evidence Selection

The selected Wikipedia page is sentence-tokenized. For each claim, the system scores sentences by lexical overlap with the claim and returns a compact evidence window around the best-matching sentence.

The retriever is also entity-aware. Candidate evidence gets a bonus when the page title or evidence window still matches the entity in the claim, and a penalty when it drifts to generic pages. This helps prevent failures such as:

- a claim about `Albert Einstein` retrieving evidence from a generic page like `Gravity`
- a fabricated biography claim being matched to a broad technology or history page only because of a few overlapping words

This reduces the chance that the NLI model sees a full page and gets distracted by irrelevant context.

### 5. Claim Verification via NLI

File: [verification/nli_model.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/verification/nli_model.py:1)

Claim verification uses `facebook/bart-large-mnli`.

For each claim:

- the system chooses the most relevant evidence sentence or evidence window
- the evidence is treated as premise
- the claim is treated as hypothesis
- the model predicts `entailment`, `neutral`, or `contradiction`

Additional safeguards are included:

- an overlap-based shortcut can upgrade obvious paraphrase matches to `entailment`
- `contradiction` is only allowed when there is enough token overlap between claim and evidence
- low-overlap evidence is prevented from creating spurious contradictions

These safeguards reduce false contradictions caused by unrelated evidence.

### 6. Scoring and Final Verdict

File: [scoring/scorer.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/scoring/scorer.py:1)

Each claim label contributes to a response-level score:

- `entailment` -> `1.0`
- `neutral` -> `0.55`
- `contradiction` -> `0.0`

The final score is the average of all claim scores.

The verdict logic then applies rules such as:

- high contradiction ratio -> `hallucinated`
- enough claims with zero entailment -> `hallucinated`
- score above factual threshold -> `factually correct`
- moderate support with no severe contradiction pattern -> `mostly correct`

This design tries to separate:

- actually contradicted responses
- partially supported responses
- unsupported fabricated responses

## End-to-End Pipeline

The full flow in [main.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/main.py:1) is:

```text
User Query
   |
   v
LLM Response Generation or Override Text
   |
   v
Claim Extraction
   |
   v
Entity Detection
   |
   v
Wikipedia Retrieval
   |
   v
Evidence Selection
   |
   v
NLI Classification
   |
   v
Score Aggregation
   |
   v
Final Verdict
```

## Frontend

File: [app.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/app.py:1)

The Streamlit app provides:

- a query input
- an optional response override box
- summary metrics for verdict, score, entity, and claim counts
- claim-by-claim evidence inspection

### Override Behavior

If the user pastes a custom response into the override box:

- generation is skipped
- claims are extracted from the pasted response
- entity detection is re-run on the pasted response
- retrieval and verification follow the override content

This makes the frontend useful both for:

- checking live model outputs
- evaluating saved outputs from any LLM

## Configuration

File: [config.py](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/config.py:1)

Key parameters include:

- `MODEL_NAME`: Groq generation model
- `TEMPERATURE`: controls generation randomness
- `MAX_TOKENS`: generation length cap
- `WIKI_CHAR_LIMIT`: number of characters kept from a page
- `WIKI_SEARCH_RESULTS`: number of search results considered
- `EVIDENCE_WINDOW_SENTENCES`: number of neighboring sentences around best evidence
- `EVIDENCE_MIN_OVERLAP`: overlap threshold for evidence quality
- `ENTITY_MATCH_BONUS`: boosts evidence that stays tied to the claim entity
- `ENTITY_MISSING_PENALTY`: penalizes evidence from pages that drift away from the claim entity
- `NLI_MIN_CONTRADICTION_OVERLAP`: contradiction guardrail
- `NLI_AUTO_ENTAILMENT_OVERLAP`: overlap threshold for auto-entailment
- scoring thresholds and verdict thresholds
- `MIN_CLAIMS_FOR_LOW_SUPPORT_HALLUCINATION`: marks a response as hallucinated when several claims are extracted but none are supported

## Installation

### 1. Create and activate a virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Set the Groq API key

PowerShell:

```powershell
$env:GROQ_API_KEY="your_api_key_here"
```

## Running the Project

### Command-Line Mode

```powershell
python main.py
```

You will be prompted for a query such as:

```text
Tell me about Albert Einstein
```

### Streamlit Frontend

```powershell
streamlit run app.py
```

## Example Output

For each run, the system returns:

- the original query
- detected main entity
- generated or overridden response
- extracted claims
- retrieval query used for each claim
- supporting evidence
- claim label
- overall hallucination score
- verdict summary

## Interpretation of Labels

- `entailment`: evidence supports the claim
- `neutral`: the system could not confidently verify or refute the claim
- `contradiction`: evidence conflicts with the claim

Important note:

`neutral` does not always mean the claim is false. It often means the current retriever or evidence selector could not find strong enough support.

At the response level, however, many `neutral` labels with zero `entailment` can still indicate a fabricated or unsupported answer, especially when multiple concrete claims were extracted.

## Strengths of the Current Approach

- modular architecture
- explainable claim-level verification
- no need for a custom-trained hallucination classifier
- easy to debug because every claim is tied to evidence
- override-aware backend, so pasted responses are verified against their own entity context
- entity-anchored retrieval that is less likely to drift to unrelated generic pages
- useful for demos and educational projects in factuality checking

## Limitations

This project is effective as a lightweight verification framework, but it still has several limitations:

- claim extraction is sentence-based, not proposition-based
- Wikipedia is the only knowledge source
- retrieval can still miss the best page for complex claims
- multi-hop claims are hard to verify with a single evidence window
- neutrals can come from retrieval weakness rather than real uncertainty
- biography-style and timeline-heavy responses remain challenging
- the NLI model is strong but not perfect for historical and paraphrased claims
- fabricated claims may still appear as `neutral` rather than explicit `contradiction` when no direct refuting evidence is retrieved

## Possible Future Improvements

- use multiple evidence sources such as Wikidata, news APIs, or search engines
- add named entity recognition and relation extraction
- split complex sentences into smaller atomic claims
- rank multiple evidence passages instead of one best window
- use contradiction-aware reranking
- add confidence calibration and evidence quality scores
- export results as JSON or CSV
- cache retrieval and model outputs for faster repeated runs

## Research Framing

This project follows a retrieval-plus-verification methodology commonly used in factuality and hallucination detection systems:

- generation produces a candidate answer
- retrieval grounds the answer in an external knowledge source
- NLI performs semantic comparison between claim and evidence
- scoring aggregates claim-level judgments into a response-level decision

In that sense, HDLR can be viewed as a compact implementation of a retrieval-augmented factual consistency checker.

## Requirements

Current dependencies in [requirements.txt](/abs/path/c:/College/6th-Sem/FNPL/Project/HDLR/requirements.txt:1):

- `groq`
- `nltk`
- `streamlit`
- `torch`
- `torchvision`
- `transformers<5`
- `wikipedia`

## Notes

- If `groq` is not installed or `GROQ_API_KEY` is missing, generation will fail gracefully.
- The Streamlit override mode can still be used to verify manually pasted responses.
- If you change Python environments, install dependencies again in the same environment used to run Streamlit.

## Authoring Tip

If you are using this for a college project report, the sections most useful for direct reuse are:

- `Objective`
- `Methodology`
- `Project Structure`
- `End-to-End Pipeline`
- `Limitations`
- `Future Improvements`
