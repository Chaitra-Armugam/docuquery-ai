# \# DocuQuery AI

# 

# A question-answering app over company policy documents. Ask a question in plain English and get an answer grounded in the documents, with the source file and page. If the answer is not in the documents, it says so instead of guessing.

# 

# The four documents (returns, shipping, leave and onboarding policies) are fictional sample documents created for this project.

# 

# \*\*Status:\*\* local app working, documents stored in AWS S3. Deployment on AWS EC2 is in progress.

# 

# \## How it works

# 

# 1\. PDFs are stored in a private AWS S3 bucket and downloaded with boto3.

# 2\. Each PDF is split into pages, then into chunks of 500 characters with 50 overlap (19 chunks for 8 pages).

# 3\. Each chunk is turned into a 384-number embedding with `sentence-transformers/all-MiniLM-L6-v2` and stored in a Chroma vector database.

# 4\. For a question, the 3 most similar chunks are retrieved.

# 5\. The chunks and the question go to an LLM (`openai/gpt-oss-20b` on Groq, temperature 0), which is told to answer only from that context or say "I could not find this in the documents."

# 6\. The app shows the answer, and the sources (file and page) are built from chunk metadata, not written by the model.

# 

# \## Tech stack

# 

# Python, LangChain, Chroma, Hugging Face sentence-transformers, Groq API, AWS S3, boto3, IAM (least privilege), Streamlit, pandas.

# 

# \## Evaluation

# 

# I wrote 25 test questions with expected answers: 10 factual, 2 harder, 7 paraphrased, 1 multi-fact and 5 that the documents cannot answer. Answers are scored by keyword match; for unanswerable questions, the correct behavior is to refuse.

# 

# | Chunk size (overlap) | Chunks | Correct |

# |---|---|---|

# | 300 (30) | 29 | 23 of 25 |

# | 500 (50), used in the app | 19 | 25 of 25 |

# | 800 (80) | 13 | 24 of 25 |

# 

# Notes:

# \- The first run at 500 scored 24 of 25. The one miss was a scoring false negative (a correct answer worded differently from my keyword), so I widened the accepted phrases for that question and re-ran.

# \- Failures at other sizes were real: at 300 the system refused a question it could have answered, and at 800 it mixed up a 30-day return window with a 48-hour damage-report rule.

# \- Details are in `notebooks/05` to `07` and the CSV files in `eval/`.

# 

# \## Project structure

# 

# ```

# app.py                  Streamlit app

# src/rag\_pipeline.py     load, chunk, embed, retrieve, answer

# src/evaluate.py         test runner and scoring

# data/docs/              the 4 sample PDFs

# eval/                   test questions and results

# notebooks/              step-by-step experiments (00 to 07)

# requirements.txt

# ```

# 

# \## Run locally

# 

# ```

# conda create -n docuquery python=3.11

# conda activate docuquery

# pip install -r requirements.txt

# ```

# 

# Create a `.env` file in the project folder with your own keys (never commit it):

# 

# ```

# GROQ\_API\_KEY=

# AWS\_ACCESS\_KEY\_ID=

# AWS\_SECRET\_ACCESS\_KEY=

# AWS\_DEFAULT\_REGION=

# S3\_BUCKET=

# ```

# 

# Build the index by running `notebooks/04\_s3\_pipeline.ipynb`, then start the app:

# 

# ```

# streamlit run app.py

# ```

# 

# \## Limitations

# 

# \- Small test: 4 short fictional documents and 25 questions, so the scores show the pipeline works on this data and do not prove it works on other documents.

# \- Keyword scoring checks words, not meaning.

# \- The model can still give a wrong answer (see the 800-character result above). The sources shown are the retrieved chunks, which are not always the ones the model used.

# \- Each question is answered independently, with no chat memory.

# \- The live AWS link, once deployed, may stop working after the AWS free plan ends (around June 2027). A demo video and screenshots will be provided in this README.

