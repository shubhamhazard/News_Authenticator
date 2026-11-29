
# 📰 News Authenticity Checker

An AI-powered news verification application that analyzes news articles, extracts factual propositions, searches the internet for supporting evidence, and evaluates claims using Natural Language Inference (NLI).

## 🚀 Features

- **News Extraction:** Extracts news article content using Jina Reader.
- **Claim Extraction:** Uses Ollama (Granite 4.1) and LangChain to identify factual propositions.
- **Web Search:** Uses Tavily Search API to find relevant external evidence.
- **Evidence Extraction:** Fetches webpage content using Jina Reader.
- **Claim Verification:** Uses Hugging Face's BART Large MNLI model to compare claims against evidence.
- **Verification Results:** Displays preliminary verdicts:
  - Supported
  - Refuted
  - Conflicting Evidence
  - Insufficient Evidence
- **Interactive Frontend:** Built using Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Frontend |
| Ollama | Local LLM inference |
| Granite 4.1 (8B) | Proposition extraction |
| LangChain | LLM application framework |
| Jina Reader API | Article and webpage extraction |
| Tavily API | Internet search |
| Hugging Face Transformers | Loading NLI model |
| BART Large MNLI | Natural Language Inference |
| PyTorch | Deep learning framework |

## 📋 Prerequisites

Before running the project, make sure you have:

1. Python 3.10 or later (Python 3.11 recommended).
2. Git installed.
3. Ollama installed.
4. An active internet connection.
5. Jina Reader API key.
6. Tavily API key.

### Required Downloads

- **Ollama:** https://ollama.com/download
- **Jina AI:** https://jina.ai/
- **Tavily:** https://tavily.com/

## 📂 Project Structure

```text
News-Authenticity-Checker/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd News-Authenticity-Checker
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install and Configure Ollama

Download and install Ollama from:

https://ollama.com/download

Pull the Granite model:

```bash
ollama pull granite4.1:8b
```

Verify installation:

```bash
ollama list
```

Make sure Ollama is running before starting the application.

### Step 5: Configure API Keys

Create a `.env` file in the root directory of the project.

Add your API keys:

```env
JINA_API_KEY=your_jina_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Replace the placeholders with your actual API keys.

**Important:** Never upload your `.env` file to GitHub.

## ▶️ Run the Application Locally

After completing the installation and configuration, follow these steps.

### Step 1: Open the Project Directory

Open your project folder in VS Code and launch the terminal.

### Step 2: Activate Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Make Sure Ollama Is Running

```bash
ollama list
```

If Ollama is not running, start the Ollama application.

### Step 4: Run the Streamlit Application

Execute:

```bash
streamlit run app.py
```

### Step 5: Open the Application in Browser

Once the Streamlit server starts, open:

http://localhost:8501

Your News Authenticity Checker application is now running locally!

## 🔍 How to Use

1. Open the News Authenticity Checker application.
2. Enter the URL of a news article.
3. Click the **Verify News** button.
4. The application extracts factual propositions.
5. It searches the internet for relevant external evidence.
6. The NLI model compares the retrieved evidence with the propositions.
7. View the verification results and source links.

## 🧠 Verification Workflow

```text
News Article URL
       |
       v
   Jina Reader
       |
       v
  Article Extraction
       |
       v
 Ollama + LangChain
       |
       v
Proposition Extraction
       |
       v
   Tavily Search
       |
       v
 External Evidence Search
       |
       v
   Jina Reader
       |
       v
 Evidence Extraction
       |
       v
 Hugging Face BART MNLI
       |
       v
   Claim Verification
       |
       v
  Verification Results
```

## ⚠️ Important Notes

- An active internet connection is required for Jina Reader and Tavily.
- Ollama runs the Granite model locally.
- The Hugging Face NLI model is downloaded during its first use and cached for subsequent executions.
- The first execution may take longer because of model downloads.
- NLI scores indicate relationships between claims and evidence; they are not probabilities that a claim is true.
- A single supporting source is not sufficient to establish factual accuracy.
- Results should be treated as preliminary AI-assisted assessments and independently verified.

## 🔒 Security

The following files and directories should be excluded from Git tracking:

```gitignore
.env
.venv/
__pycache__/
*.pyc
.streamlit/secrets.toml
```

## 👨‍💻 Quick Start

For subsequent executions, open the project terminal and run:

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

---

**Disclaimer:** This application is an AI-assisted news verification tool. It is not a substitute for professional fact-checking or verification using authoritative sources.
