# Mental Health Question Answering with RAG

*Joaquín Torres Bravo · Human Language Engineering · UPC*

[Project Report](docs/report.pdf)

Does access to scientific abstracts help an LLM answer mental health questions? What happens when it has to find the right article in a larger collection?

This project evaluates retrieval-augmented generation (RAG) on [MHQA-Gold](https://huggingface.co/datasets/jastorj/MentQA). Each multiple-choice question has a reference answer and a source article. This lets us measure both **whether the retriever finds the source** and **whether the LLM answers correctly**.

## How it works

**BM25** matches terms in the question to the text of each passage. **MiniLM** compares their meaning using embeddings. Each retriever ranks articles by their best-scoring passage. GPT-OSS-20B then receives the titles and full abstracts of the top three articles.

We add articles in stages to create three collections. Every collection contains the original sources, so we can study how additional articles affect retrieval.

## Results

On 2,371 test questions, GPT-OSS-20B achieved **76.5%** accuracy without evidence and **92.7%** when given the source abstract directly (Oracle).

| Answer accuracy with RAG | Small corpus | Large corpus |
|---|---:|---:|
| BM25 | 92.8% | 91.1% |
| MiniLM | 89.2% | 84.8% |

Both retrievers improved on the baseline. Accuracy fell as the collection grew, with a larger drop for MiniLM.

[Retrieval results for all three collections](results/retrieval/test/overall.csv) · [Answer accuracy](results/tables/test/generation_overall.csv)

## Repository guide

| Notebook | Purpose |
|---|---|
| [01 · Data exploration](notebooks/01_Data_Exploration.ipynb) | Download MHQA and define the development and test sets. |
| [02 · Knowledge base](notebooks/02_Knowledge_Base.ipynb) | Fetch PubMed abstracts, build the collections and split abstracts into passages. |
| [03 · Retrieval](notebooks/03_Retrieval.ipynb) | Compare how often BM25 and MiniLM retrieve the source article. |
| [04 · Generation](notebooks/04_Generation.ipynb) | Compare three versus five abstracts on development questions and freeze the settings. |
| [05 · Final evaluation](notebooks/05_Final_Evaluation.ipynb) | Evaluate on the test set and compare accuracy when the source is retrieved or missed. |

The notebooks use shared Python code in [src/](src/). Saved tables and figures are in [results/](results/).

## Run locally

Use a fresh Python 3.11 environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Run notebooks 01–05 in order. **Groq API calls are disabled by default and may incur charges.** To generate new answers, add `GROQ_API_KEY=your_key` to a local `.env` file in the repository root. Set `ALLOW_API = True` in 04 and `RUN_TEST = True` in 05.
