

<div align="center">

# 🧠 Adaptive RAG · XAI · MLOps

### Ask questions about ML research. Get grounded answers. See exactly *why*.

<br/>

> Built on 50 arXiv papers · Local retrieval · Groq-hosted generation

<br/>

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Groq](https://img.shields.io/badge/Generation-Groq-FF7000?style=for-the-badge)](https://console.groq.com/)
[![SQLite](https://img.shields.io/badge/Vector%20Store-SQLite-FF6B35?style=for-the-badge)](https://sqlite.org/)
[![W&B](https://img.shields.io/badge/Tracking-W%26B-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black)](https://wandb.ai)
[![RAGAS](https://img.shields.io/badge/Eval-RAGAS-5C4EE5?style=for-the-badge)](https://docs.ragas.io)


<br/>

**[⚡ Quick Start](#-quick-start) · [🏗️ Architecture](#️-architecture) · [🖼️ Screenshots](#️-screenshots--walkthrough) · [📊 Results](#-results)**

</div>

---

## 🤔 What problem does this solve?

Normal AI chatbots **hallucinate** — they sound confident but sometimes make things up entirely.

```
❌  Normal AI:   Question → [black box] → Answer  (could be made up)

✅  This system: Question → Find real evidence → Generate answer → Explain sources
```

You ask a question about machine learning research. The system finds the most relevant chunks from **50 real ArXiv papers**, writes an answer using only those chunks, and tells you **exactly which paper contributed how much** to the answer — with percentages.

---

## ✨ What makes this different

Most RAG projects do `embed → retrieve → answer` and stop there. This project adds three layers:

**🧭 1. Adaptive Query Routing**

The system classifies your query before searching:

| Query type | Strategy | Example |
|---|---|---|
| Simple / definitional | BM25 keyword search | *"What is RAG?"* |
| Complex / conceptual | Dense + BM25 hybrid (70/30) | *"How does KL divergence prevent policy drift in RLHF?"* |

For a complex query with `top_k=1`, the router requests one candidate from each retriever before ranking. If dense retrieval returns no matches, the keyword candidate can still fill that slot.

Run the offline ranking and Space sync tests from the project root with `python -m unittest discover -s tests -v` after installing the retrieval dependencies.

**🔬 2. XAI — Explainable chunk attribution**

Most people apply SHAP to classifiers. This project applies **SHAP-style ablation scoring to retrieval** — showing which source chunk was responsible for what percentage of the final answer.

```
Query: "explain the role of KL divergence in RLHF training"

  #1  ████████████  33.3%  Iterative Preference Learning (KL-Constraint paper)
  #2  ████████░░░░  25.0%  RLHF Deciphered: A Critical Analysis
  #3  ██████░░░░░░  20.8%  RLHF Deciphered (chunk 35)
  #4  ██████░░░░░░  20.8%  RLHF Deciphered (chunk 56)
  #5  ░░░░░░░░░░░░   0.0%  Iterative Preference Learning  ← caught as irrelevant
```

**📊 3. Automated RAGAS Evaluation**

Every run is graded automatically with real eval metrics — no manual checking.

---

## 🏗️ Architecture

```
                        ┌─────────────────┐
                        │   Your Question  │
                        └────────┬────────┘
                                 │
                        ┌────────▼────────┐
                        │  Query Router   │  ← classifies: simple / complex
                        └────────┬────────┘
                                 │
               ┌─────────────────┴──────────────────┐
               ▼                                     ▼
     ┌─────────────────┐                  ┌──────────────────┐
     │   BM25 Search   │                  │  Dense Retrieval  │
     │ (keyword match) │                  │  BGE + SQLite   │
     └────────┬────────┘                  └────────┬─────────┘
               │                                    │
               └──────────────┬─────────────────────┘
                              │
                   ┌──────────▼──────────┐
                   │  Score Normalizer   │  ← 70% dense / 30% BM25
                   └──────────┬──────────┘
                              │
                   ┌──────────▼──────────┐
                   │     Llama 3.1      │  ← streams grounded answer
                   │      via Groq       │
                   └──────────┬──────────┘
                              │
                   ┌──────────▼──────────┐
                   │     XAI Layer       │  ← SHAP-style chunk attribution
                   └──────────┬──────────┘
                              │
               ┌──────────────┴───────────────┐
               ▼                              ▼
     ┌──────────────────┐          ┌──────────────────┐
     │   RAGAS Eval     │          │  W&B Dashboard   │
     │  (auto grading)  │          │ (experiment log)  │
     └──────────────────┘          └──────────────────┘
```

---

## 📁 Project structure

```
adaptive-rag-xai/
│
├── 📂 data/
│   ├── raw/                 # Downloaded ArXiv PDFs (auto-generated)
│   ├── processed/           # Chunked documents as JSON
│   ├── chroma/              # Preserved legacy Chroma data
│   └── vector_index.sqlite3 # Local cosine vector index
│
├── 📂 ingestion/
│   └── fetch_papers.py      # Downloads 50 ArXiv PDFs, parses + chunks them
│
├── 📂 retrieval/
│   ├── bm25_retriever.py    # BM25 keyword search
│   ├── dense_retriever.py   # BGE embeddings + exact cosine search
│   ├── router.py            # Query classifier + hybrid score merger
│   └── vectorstore.py       # Builds the SQLite vector index
│
├── 📂 generation/
│   └── generator.py         # Groq streaming generation with system prompt
│
├── 📂 xai/
│   └── chunk_explainer.py   # Ablation-based SHAP-style chunk attribution
│
├── 📂 evaluation/
│   └── ragas_eval.py        # RAGAS: faithfulness, relevancy, precision, recall
│
├── 📂 mlops/
│   └── tracker.py           # W&B logging for retrieval, XAI, and eval metrics
│
├── 📂 demo/
│   └── app.py               # Gradio UI — answer + sources + XAI panel
│
├── pipeline.py              # End-to-end: retrieve → generate → explain → log
├── evaluate.py              # Run RAGAS evaluation + push to W&B
├── verify.py                # Dependency health check
└── requirements.txt
```

---

## ⚡ Quick Start

### Prerequisites

| Requirement | Version | Install |
|---|---|---|
| Python | 3.11+ | [python.org](https://python.org) |
| Groq API key | Required for answers and explanations | [Groq Console](https://console.groq.com/keys) |
| Ollama | Used for the RAGAS evaluation | [Ollama](https://ollama.com/) |
| macOS Apple Silicon | macOS 14+ on M1 or newer | Required for MLX and patched PyTorch wheels |
| RAM | 16GB minimum, 24GB recommended | — |

> **Windows / Linux users:** Replace `mlx-lm` with `bitsandbytes` + `unsloth` in `requirements.txt`. Everything else is identical.

---

### 1. Clone and set up

```bash
git clone https://github.com/Aadithyaar22/adaptive-rag-xai.git
cd adaptive-rag-xai

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
pip install groq
```

---

### 2. Start Ollama for evaluation

Skip this step for the CLI and browser demo. For the RAGAS evaluation, install `langchain-ollama` with pip, then open a **separate terminal tab** and keep Ollama running:

```bash
ollama serve
```

In your main tab:

```bash
ollama pull mistral
```

> Downloads Mistral-7B (~4GB). Only needed once.

---

### 3. Configure environment variables

```bash
cp .env.example .env
```

Fill in `.env`. The CLI and demo use Groq for answer generation and chunk scoring. Retrieved text and the query are sent to Groq. The Ollama settings apply to the evaluator:

```env
GROQ_API_KEY=your_groq_api_key
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral
HF_TOKEN=your_huggingface_token      # huggingface.co/settings/tokens (free)
WANDB_API_KEY=your_wandb_key         # wandb.ai/authorize (free, optional)
```

---

### 4. Verify setup

```bash
python verify.py
```

Check the scientific dependencies and Apple MPS (Metal GPU). The script also checks for local Ollama for the evaluator. Verify the Groq SDK separately with `python -c 'from groq import Groq'`:

![Verify output showing all green checkmarks, Ollama running, MPS active](screenshots/01_verify.png)

> The screenshot shows a prior Apple Silicon setup with evaluation dependencies and Ollama enabled.

---

### 5. Build the knowledge base

```bash
python ingestion/fetch_papers.py
```

Downloads 50 real ArXiv PDFs across RAG, RLHF, XAI, transformers, and fine-tuning. Parses and chunks them into 500-word pieces with 50-word overlaps:

![Ingestion output showing 50 papers fetched and 1206 total chunks saved](screenshots/02_ingestion.png)

> 50 papers fetched, 1,206 chunks saved to `data/processed/documents.json`. Some papers may fail to download due to ArXiv rate limiting — that's normal and expected.

The checked-in SQLite index already contains the existing 1,325 chunks and their original embeddings. If you regenerate the corpus, rebuild the index:

```bash
python -m retrieval.vectorstore
```

To migrate a custom legacy collection, stop any writers and use a separate temporary environment with the Chroma version that can read the source. Only migrate a trusted local directory. Chroma is not needed to run Adaptive RAG.

```bash
python -m scripts.migrate_chroma path/to/legacy/chroma --destination path/to/migrated.sqlite3
```

The command opens a copy of the legacy directory and refuses to overwrite an existing destination. After validating the migrated file, back up your active index and place the new file at `data/vector_index.sqlite3`. Keep matching processed documents for BM25. The SQLite backend uses exact cosine similarity, so the order can differ from the old approximate index.

> 1,206 chunks embedded using `BAAI/bge-small-en-v1.5` in 33 seconds on M4 Metal. The `UNEXPECTED: embeddings.position_ids` warning is harmless — just an architecture key mismatch, safe to ignore.

> **These two steps only need to run once.** Results are saved to disk permanently.

---

### 6. Run the pipeline

```bash
python pipeline.py
```

**Simple query — routes to BM25 keyword search:**

![Pipeline output for simple query showing BM25 strategy, answer, and XAI scores](screenshots/04_pipeline_simple.png)

> Query *"What is RAG"* gets classified as `simple` and routed to BM25 keyword search. The answer cites Lewis et al. 2020 — the original RAG paper. XAI shows one chunk dominated at 95% contribution, correctly identifying the most relevant source.

**Complex query — routes to Dense + BM25 hybrid:**

![Pipeline output for complex RLHF query showing hybrid strategy, detailed answer, and XAI ranking](screenshots/05_pipeline_complex.png)

> Query *"Explain the role of KL divergence in RLHF training"* gets classified as `complex` and routes to dense + BM25 hybrid (70/30). This earlier run used Mistral to stream a cited answer. The XAI layer ranks all 5 chunks — the top contributor (33.3%) is from *"Iterative Preference Learning for RLHF under KL-Constraint"* — exactly the right paper.

---

### 7. Launch the Gradio UI

From the repository root, start the interface on loopback without a public Gradio link.

```bash
python -c 'from demo.app import demo; demo.launch(share=False, server_name="127.0.0.1")'
```

Open the local URL printed by Gradio. Enter a question and choose the number of chunks. The results include the answer, retrieved sources, contribution ranking and routing details.

Running `python -m demo.app` requests a public link because the module entry point sets `share=True`. Use the command above for a private interface. Model requests can still use your configured provider.

---

### 8. Run RAGAS evaluation (optional)

```bash
python evaluate.py
```

Automatically grades the system on 3 test queries using Mistral as the judge:

![RAGAS evaluation results showing Context Precision 1.000 and Answer Relevancy 0.734](screenshots/07_ragas.png)

> **Context Precision: 1.000** — every retrieved chunk was genuinely relevant, zero noise. **Answer Relevancy: 0.734** — answers are on-topic and address the question directly. Faithfulness and Context Recall show `n/a` because Mistral-7B locally doesn't always produce the strict JSON format those metrics require (a known limitation with local 7B models as RAGAS judges).

---

### 9. View W&B experiment dashboard

Every pipeline run and evaluation automatically logs to Weights & Biases:

![W&B dashboard showing multiple runs with retrieval top score, num chunks, and avg score panels](screenshots/08_wandb.png)

> The W&B dashboard tracks every run — retrieval top scores, number of chunks retrieved, average retrieval scores, XAI contributions, and RAGAS metrics — across all queries. Each coloured bar is a separate pipeline run. This is what production ML experiment tracking looks like.

**[View live dashboard →](https://wandb.ai/aadithyaar22-innomatics-research-labs/adaptive-rag-xai)**

---

## 🔄 Coming back to the project

Every new terminal session needs just these three things:

```bash
# Tab 1 — keep running
ollama serve

# Tab 2 — your working tab
cd adaptive-rag-xai
source venv/bin/activate

# Then pick what you need
python pipeline.py      # ask questions via terminal
python -c 'from demo.app import demo; demo.launch(share=False, server_name="127.0.0.1")'
python evaluate.py      # run RAGAS + log to W&B
```

The knowledge base is already on disk — no rebuilding needed.

---

## 🛠️ Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `Connection refused` during evaluation | Ollama is stopped | Run `ollama serve` in a separate tab |
| Groq credentials error | Missing or invalid `GROQ_API_KEY` | Add a valid key to `.env` |
| `No module named 'retrieval'` | Wrong directory or venv inactive | `cd adaptive-rag-xai && source venv/bin/activate` |
| `WANDB_API_KEY invalid` | Placeholder in .env | Run `wandb login` and paste real key |
| Missing vector index | The SQLite index is absent | Run `python -m retrieval.vectorstore` |
| `ModuleNotFoundError` | Dependency missing | Run `pip install -r requirements.txt` |
| First response slow | Model cold start | Wait ~10s — subsequent responses are faster |

---

## 📊 Results

| Metric | Score | Threshold | Status |
|---|---|---|---|
| Context Precision | **1.000** | > 0.6 | 🟢 Perfect |
| Answer Relevancy | **0.734** | > 0.7 | 🟢 Strong |
| Faithfulness | n/a* | > 0.7 | — |
| Context Recall | n/a* | > 0.5 | — |

> \* Requires strict JSON output from the LLM judge. Mistral-7B locally doesn't produce consistent JSON for these specific metrics. A GPT-4o judge resolves this — listed as a future improvement.

---

## 🧰 Full tech stack

```
LLM Inference       Groq · Llama 3.1 8B Instant
Fine-tuning         MLX-LM LoRA (Apple Metal native, no CUDA)
Vector Store        SQLite + NumPy (persistent local)
Embeddings          BAAI/bge-small-en-v1.5 (sentence-transformers)
Keyword Search      BM25 (rank-bm25)
Orchestration       LangChain · LangChain-Community
XAI                 SHAP · custom ablation scorer · BertViz
Evaluation          RAGAS · Ollama/Mistral · Evidently AI
Experiment Track    Weights & Biases · MLflow
Demo UI             Gradio
PDF Parsing         PyMuPDF
Paper Fetching      arxiv Python client
```

---

## 🚧 Limitations & future work

- **Corpus scale** — 50 papers is a solid demo. Scaling to 500+ would stress-test retrieval precision at production scale.
- **Fine-tuning** — MLX-LM LoRA fine-tuning on domain-specific QA pairs is the planned next phase.
- **XAI granularity** — current method scores whole chunks. Sentence-level attribution via BertViz attention weights is a natural next step.
- **RAGAS judge** — swapping to GPT-4o as judge unlocks Faithfulness and Context Recall metrics fully.
- **Hosted demo** — The [Hugging Face Space](https://huggingface.co/spaces/Aadithya1122/adaptive-rag-xai) uses Streamlit and Groq. GitHub Actions syncs the retrieval, generation, explanation, and corpus files into the Space.

---

## 👤 About

Built by **Aadithya** — CSE (AI & ML) undergrad passionate about production ML systems.

This project demonstrates real ML engineering thinking: retrieval strategy design, explainability applied to retrieval (not just classification), automated evaluation with measurable metrics, and end-to-end MLOps — all running locally on Apple Silicon.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/aadithyaar)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Aadithyaar22)

---

<div align="center">

**If this helped you, please ⭐ star the repo**

*Built on MacBook Air M4 · Runs entirely locally · No cloud GPU required*

</div>
