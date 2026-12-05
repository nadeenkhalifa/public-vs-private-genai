# Private vs. Public Generative AI Models: A Business and Security Perspective

Code, data and results for my Business Informatics bachelor thesis at the German International University (GIU).

## Research question
When should an organisation choose a private (self-hosted) generative AI model over a public API model? The comparison looks at answer quality, privacy, speed, cost, robustness and language.

## Setup
- Private model: Mistral, run locally with Ollama on an NVIDIA T4 GPU (Kaggle)
- Public model: Gemini via API
- Dataset: PUPA-TNB ([Columbia-NLP/PUPA](https://huggingface.co/datasets/Columbia-NLP/PUPA)), 237 queries with private user information
- Judges: gpt-oss:20b (main) and qwen3:32b (second judge), following Li et al. (2025)
- Second run on an Arabic-translated version of the dataset

## Repository layout
| Folder | Contents |
|---|---|
| `app/` | Streamlit dashboard and decision advisor |
| `notebooks/` | Kaggle notebooks: main run, both judges, the Arabic runs, and the translation notebook |
| `figures/` | Figures for the original dataset |
| `arabic_run/` | Data, results and figures for the Arabic-translated run |
| `results/` | Results, including the human validation |
| `human_check/` | Human check of judge ratings |
| `*.py` | Analysis, verification and plotting scripts |

## Running the dashboard
pip install -r app/requirements_app.txt
streamlit run app/Home.py

## Main results (original dataset)
| Measure | Private (Mistral) | Public (Gemini) |
|---|---|---|
| Quality, gpt-oss judge (lenient / strict) | 72.5% / 64.4% | 94.5% / 91.1% |
| Quality, Qwen judge (lenient / strict) | 97.5% / 95.8% | 97.5% / 94.9% |
| Leakage, gpt-oss / Qwen judge | 74.2% / 81.0% | 76.0% / 83.0% |
| Exposure to a third party | 0% | 100% |
| SEM-BLEU | 0.418 | 0.364 |
| Median latency | 11.70 s | 2.35 s |
| Cost per 1K tokens | $0.00696 | $0.00263 |

The Arabic-translated run changes no conclusion: all quality, leakage and SEM-BLEU values stay within 3 points.

## Author
Nadeen Khalifa, supervised by Dr. Minar El-Aasser
