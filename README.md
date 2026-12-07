# Career Compass — ML & NLP Experiments

A collection of Jupyter notebook experiments exploring **skill extraction, skill normalization, and resume-to-job matching** using natural language processing (NLP), information retrieval, and machine learning.

This research repository supports **Career Compass**, a BCIT Bachelor of Applied Computer Science major project. It documents the experimental work behind the skill intelligence engine, including alternative approaches, error analysis, and the evolution of the N3 V2 hybrid extraction pipeline.

> **Project status:** Research and development. Results are preliminary and should not be interpreted as validated production accuracy or hiring recommendations.

## Table of Contents

- [Research Objectives](#research-objectives)
- [Experimental Approaches](#experimental-approaches)
- [Skill Knowledge Library](#skill-knowledge-library)
- [N3 V2 Hybrid Extraction Pipeline](#n3-v2-hybrid-extraction-pipeline)
- [Evaluation Methodology](#evaluation-methodology)
- [Preliminary Findings](#preliminary-findings)
- [Getting Started](#getting-started)
- [Limitations and Future Work](#limitations-and-future-work)
- [Related Application](#related-application)
- [Data Use and Acknowledgments](#data-use-and-acknowledgments)

## Research Objectives

Traditional keyword matching can miss alternative expressions of the same skill, confuse ambiguous terms, and produce irrelevant matches from surrounding text. This project investigates how to extract meaningful skill evidence from resumes and job postings and map it to standardized skill identities.

The research focuses on:

- Comparing dictionary-based, statistical, embedding-based, NER and LLM-based approaches.
- Improving extraction precision and recall without excessive processing overhead.
- Normalizing synonyms, abbreviations and formatting variations to canonical skill IDs.
- Reducing false positives caused by ambiguous aliases, incomplete phrases and irrelevant document sections.
- Evaluating exact and semantic resume-to-job matching and explaining matched and missing skills.
- Translating experimental findings into a maintainable extraction engine for the Career Compass application.

## Experimental Approaches

The notebooks represent successive experiments rather than a single end-to-end executable pipeline. Earlier methods are retained as baselines and alternatives for comparison.

| Approach | Techniques / tools | Research purpose |
| --- | --- | --- |
| Exact matching | Canonical names, keyword lookup, FlashText | Establish an efficient, interpretable baseline |
| Character n-grams | Substring and character-level features | Investigate spelling and formatting variation |
| Word n-grams | Multiword candidate generation | Capture technical phrases and compound skills |
| TF-IDF | Sparse text vectors and similarity | Explore lexical similarity and document relevance |
| NLP / NER | spaCy, PhraseMatcher, Hugging Face skill extraction models | Detect skill mentions using linguistic or learned patterns |
| Zero-shot NER | GLiNER | Extract skill entities using configurable entity labels |
| Semantic embeddings | Sentence-BERT (`all-MiniLM-L6-v2`), cosine similarity | Retrieve semantically related skill candidates and investigate skill matching |
| Local LLMs | Qwen3 via Ollama (0.6B, 1.7B and 4B variants) | Explore contextual extraction and candidate discovery |
| Hybrid extraction (N3 / N3 V2) | FlashText, sentence-aware n-grams, alias validation, optional semantic retrieval | Combine efficient candidate detection with controlled normalization and contextual safeguards |

These experiments address different tasks. Skill extraction identifies mentions, normalization maps them to skill identities, and matching compares the resulting skill sets. Their results should be evaluated separately.

## Skill Knowledge Library

The skill library is based on occupational skill resources, including **ESCO** and **Lightcast**, with additional normalization and review logic developed for the project.

The library experiments investigate:

- Vocabulary expansion and source provenance.
- Canonical skill names, alternate labels, synonyms and aliases.
- Duplicate detection and reviewed concept grouping.
- Ambiguous aliases and unsafe mappings.
- Embedding generation, candidate retrieval and cache management.
- Versioning and migration from spreadsheet-based experiments to PostgreSQL-backed skill data.

Examples of normalization and ambiguity:

| Input | Expected interpretation |
| --- | --- |
| PowerQuery | Power Query |
| Excel | Microsoft Excel, when context supports it |
| pandas | Pandas (Python Package) |
| Data cleaning | Data Cleansing |
| ML | Ambiguous: resolve using context or leave unresolved |
| Semi-Supervised Learning | Preserve as a distinct concept from Machine Learning |

Semantic relatedness does not necessarily imply equivalence. A broad term should not automatically be mapped to a narrower skill, and distinct concepts should not be merged solely because their embeddings are similar.

## N3 V2 Hybrid Extraction Pipeline

N3 V2 is the current working extraction direction developed through the notebook experiments. The diagram describes the research design; individual notebook versions may implement different subsets of these stages.

```mermaid
flowchart TD
    A[Resume or job description] --> B[Text extraction and normalization]
    B --> C[Section and sentence processing]
    C --> D[Candidate generation]
    D --> E[FlashText and canonical or alias lookup]
    D --> F[Sentence-based word n-grams]
    E --> G[Candidate validation]
    F --> G
    G --> H{Reliable skill identity?}
    H -->|Yes| J[Standardized skill ID and evidence]
    H -->|Unresolved| I[Optional semantic retrieval or review]
    I --> K{Sufficient evidence?}
    K -->|Yes| J
    K -->|No| L[Retain unresolved or reject candidate]
    J --> M[Deduplication and skill set]
    M --> N[Evaluation or resume-to-job matching]
```

Key design choices explored in the N3 experiments include:

- Sentence-aware 1–5 word n-gram generation and section-aware extraction.
- Preservation of technical punctuation in expressions such as `C++`, `C#`, `.NET`, `Node.js`, and `CI/CD`.
- Canonical-name priority, controlled alias matching, and context-dependent alias restrictions.
- Candidate overlap handling, deduplication, and similarity threshold experiments.
- Preservation of the original matched text for diagnostic review and traceability.

### Error Analysis and Refinement

| Failure mode | Example | Refinement direction |
| --- | --- | --- |
| Irrelevant sections | Employment Equity detected as a job requirement | Section relevance filtering |
| Incorrect word boundaries | enterprise-scale → Scale (Map) | Validate original spans and punctuation |
| Incomplete phrases | Machine Learning Platforms → Learning Platforms | Phrase completeness and overlap validation |
| Ambiguous abbreviations | ML assigned to an unrelated concept | Context-sensitive resolution or abstention |
| Incorrect grouping | Machine Learning merged with Semi-Supervised Learning | Review concept equivalence and preserve distinct IDs |
| Missing vocabulary | A valid skill has no library entry | Expand and review vocabulary and aliases |

These refinements are ongoing; not every safeguard has been implemented or validated in every notebook version.

## Evaluation Methodology

Development experiments use synthetic resumes across 12 occupational profiles and paired job descriptions, including software engineering, data science, cybersecurity, finance, HR and other industries. These cases are useful for regression testing but do not constitute a representative held-out benchmark.

For a controlled evaluation, compare algorithms using the same annotated documents, skill library version, matching rules and execution environment. Record extraction and normalization errors separately.

| Metric | Definition |
| --- | --- |
| Precision | TP / (TP + FP): proportion of predicted skills that are correct |
| Recall | TP / (TP + FN): proportion of expected skills recovered |
| F1-score | 2 × Precision × Recall / (Precision + Recall) |
| Excluded-line FPR | FP lines / (FP lines + TN lines): proportion of explicitly excluded lines with at least one incorrect detection |
| Runtime | Processing time per document under recorded hardware and model settings |
| Skill coverage | Matched unique required skill IDs / total unique required skill IDs |

TP, FP and FN for precision, recall and F1 refer to skill predictions within the annotated evaluation scope. Excluded-line FPR uses a separate line-level counting unit. Undefined denominators should be reported as unavailable rather than zero.

Skill coverage is a matching score, not an extraction accuracy metric, probability of qualification, or hiring probability.

## Preliminary Findings

### Extraction Methods

Development observations suggest that dictionary lookup is computationally efficient but depends heavily on vocabulary quality; GLiNER can detect contextual mentions quickly but may miss relevant skills; local Qwen extraction can identify additional candidates at substantially greater processing cost. Embedding-based retrieval can help with alternative expressions but may also introduce overly broad or unrelated candidates.

The following historical **resume extraction benchmark** illustrates why several metrics must be considered together:

| Method | Precision | Recall | F1-score | Excluded-line FPR |
| --- | ---: | ---: | ---: | ---: |
| Exact canonical baseline | 72.41% | 46.67% | 56.76% | 16.67% |
| N3 V2 | 66.67% | 48.89% | 56.41% | 0.00% |

In this reported Testing Lab run, N3 V2 reduced excluded-line detections and slightly increased recall, while precision declined and F1 remained similar. A zero excluded-line FPR does not imply zero skill-level false positives. These are historical project observations, not independently reproduced notebook results or final accuracy claims.

### Resume-to-Job Matching

An earlier synthetic data analyst case explored how extraction thresholds, deduplication and semantic matching affect reported skill coverage.

| Configuration | Resume skills | Job skills | Matched skills | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Exact matching, extraction threshold 0.50 | 40 | 40 | 13 | 32.50% |
| Exact matching, extraction threshold 0.70 | 27 | 26 | 13 | 50.00% |
| Deduplicated exact matching, threshold 0.70 | 19 | 18 | 9 | 50.00% |
| Deduplicated semantic matching, threshold 0.70 | 19 | 18 | 11 | 61.11% |

The threshold values refer to historical extraction configurations, not validated downstream matching thresholds. Coverage increased partly because the extracted job skill denominator changed. The semantic comparison also requires independent review of predicted matches. This example is illustrative, not evidence of generalization or superior accuracy.

The application prototype currently uses deterministic skill-ID matching; semantic matching remains an experimental research direction.

## Technology Stack

| Area | Tools explored |
| --- | --- |
| Environment | Python, Jupyter Notebook / JupyterLab |
| Data processing | pandas, NumPy, CSV / Excel |
| Text processing | regular expressions, FlashText, spaCy |
| Machine learning / retrieval | scikit-learn, Sentence Transformers, Hugging Face |
| Model experiments | GLiNER, Qwen3, Ollama, PyTorch |
| Document parsing | pypdf, python-docx |
| Skill data | ESCO, Lightcast, PostgreSQL |

## Getting Started

### 1. Clone the repository

```powershell
git clone https://github.com/Claireko2/Career-Compass-ML-Experiments.git
cd Career-Compass-ML-Experiments
```

### 2. Create and activate a Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies

If a `requirements.txt` is available, use it to install the recorded dependencies. Otherwise, the following is a suggested starting environment (not a verified pinned dependency list):

```powershell
python -m pip install jupyterlab ipykernel pandas numpy scikit-learn openpyxl
python -m pip install flashtext spacy sentence-transformers pypdf python-docx
```

Some notebooks may also require model-specific packages such as `gliner`, `transformers`, `torch`, or `psycopg2-binary`. Install these only as needed. If a notebook uses the spaCy English pipeline:

```powershell
python -m spacy download en_core_web_sm
```

For Ollama experiments, install Ollama separately, start its local service and pull the exact Qwen model tag specified in the relevant notebook. Hugging Face models may require downloads on their first run.

### 4. Launch JupyterLab

```powershell
python -m ipykernel install --user --name career-compass-ml --display-name "Python (Career Compass ML)"
python -m jupyterlab
```

Select the Career Compass kernel and open the notebook you want to explore.

### 5. Prepare experiment inputs

Before executing a notebook:

- Review its imports, file paths, model identifiers and configuration cells.
- Replace machine-specific absolute paths with paths to your local data and output directories.
- Obtain the appropriate skill-library version and authorized or synthetic input documents.
- Configure PostgreSQL only for notebooks that access the database; keep credentials outside source code.
- Run prerequisite library preparation or embedding cells before dependent experiments.

Historical notebooks may require inputs generated by earlier experiments. Full reproducibility requires preserving data versions, model versions, thresholds, package versions and execution hardware. Large generated embeddings, model caches and restricted datasets may need to be recreated locally.

## Limitations and Future Work

- Freeze the skill library and reviewed annotations for a controlled comparison of all extraction methods.
- Evaluate on independent, unseen resume and job posting samples.
- Improve job posting section relevance, phrase completeness and ambiguous alias handling.
- Compare model runtime, precision, recall, F1 and excluded-line FPR under consistent settings.
- Evaluate unknown skill discovery separately from canonical skill normalization.
- Improve reproducibility through pinned dependencies, relative paths, configuration files and standardized experiment outputs.
- Integrate validated extraction improvements into the existing Career Compass application.

The current datasets and experiments do not establish general-purpose extraction accuracy, fairness, or production readiness. Missing skill evidence in a resume does not demonstrate that a person lacks the skill.

## Related Application

The experimental notebooks are separated from the application repository to keep research iterations independent of application development.

**[Career Compass — Application Prototype](https://github.com/Claireko2/Major_Project_CareeCompass)**

The application applies standardized skill extraction to resume processing, job recommendations, candidate matching demonstrations, occupational insights, and a modular Testing Lab.

## Data Use and Acknowledgments

This project uses or investigates resources from:

- [ESCO — European Skills, Competences, Qualifications and Occupations](https://esco.ec.europa.eu/)
- [Lightcast Open Skills](https://lightcast.io/open-skills)
- [spaCy](https://spacy.io/), [FlashText](https://github.com/vi3k6i5/flashtext), and [scikit-learn](https://scikit-learn.org/)
- [Sentence Transformers](https://www.sbert.net/), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), and [GLiNER](https://github.com/urchade/GLiNER)
- [Hugging Face](https://huggingface.co/) and [Ollama](https://ollama.com/)

Third-party datasets, model weights and software remain subject to their respective licenses and terms. Verify redistribution permissions before publishing skill libraries, job postings or generated artifacts containing third-party data. Do not commit private resumes, API keys, database credentials, `.env` files or local model caches. Notebook outputs should also be checked for sensitive information before publication.

---

**Career Compass | BCIT Bachelor of Applied Computer Science | Major Project**
