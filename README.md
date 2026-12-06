# CodeFix AI
### Context-Aware Code Analysis and Automated Repair Using Fine-Tuned Small Language Models

CodeFix AI is an AI-powered Python code assistant designed to analyze, debug, repair, review, generate, and optimize Python code using a fine-tuned small language model.

The project uses Qwen2.5-Coder-0.5B-Instruct as its base model and applies QLoRA-based fine-tuning to adapt it for code-related tasks.

## Features

- **Debug & Repair:** Identify and suggest fixes for code errors.
- **Code Review:** Analyze code and provide improvement suggestions.
- **Code Generation:** Generate Python code from natural-language instructions.
- **Code Optimization:** Suggest improvements to existing code.
- **Syntax Validation:** Check generated code for Python syntax errors.
- **Local Inference:** Run the model locally through a Streamlit interface.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Base Model | Qwen2.5-Coder-0.5B-Instruct |
| Fine-Tuning | QLoRA |
| Adapter Framework | PEFT |
| Model Framework | PyTorch |
| Model Loading | Hugging Face Transformers |
| User Interface | Streamlit |
| Configuration | Python dotenv |
| Training Hardware | NVIDIA Tesla T4 |

## Model Training

The base model was fine-tuned using QLoRA.

**Training configuration:**
- Base model: `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- Fine-tuning method: QLoRA
- GPU: NVIDIA Tesla T4
- Training epochs: 3
- Selected inference checkpoint: Epoch 1

### Training History

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 0.1374 | 0.2084 |
| 2 | 0.0973 | 0.2092 |
| 3 | 0.0759 | 0.2148 |

Epoch 1 was selected for inference based on the validation-loss results.

## Evaluation Results

The baseline model and fine-tuned model were compared using the project's evaluation metrics.

| Metric | Baseline | Fine-Tuned |
|---|---:|---:|
| Exact Match | 0.00% | 1.75% |
| Code Similarity | 39.78% | 93.02% |
| Syntax Validity | 17.54% | 12.28% |
| Average Latency | 22.95 sec | 40.92 sec |

### Observations

- Code similarity increased from 39.78% to 93.02%.
- Exact match increased from 0% to 1.75%.
- Syntax validity decreased from 17.54% to 12.28%.
- Average inference latency increased from 22.95 to 40.92 seconds.

These results show improved similarity to reference code, while syntax validity and inference speed remain areas for improvement.

## Project Structure

```text
CodeFix_AI/
│
├── analyzer/
├── data/
│   ├── raw/
│   └── processed/
│
├── evaluation/
├── interface/
│   ├── app.py
│   ├── app_backup.py
│   └── app_before_final.py
│
├── models/
│   └── fine_tuned_model/
│
├── reports/
├── results/
│   ├── experiment_logs/
│   ├── graphs/
│   └── metrics/
│
├── tests/
├── training/
│
├── experiment_config.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/hello10-source/CodeFix-AI.git
cd CodeFix-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up the fine-tuned adapter

Model weights and checkpoints are not included in this GitHub repository because of their size.

Obtain the trained Epoch 1 adapter and place its files in:

```text
models/fine_tuned_model/checkpoint_epoch_1/
```

The directory must contain the required adapter configuration, model weights, and tokenizer files.

The application uses the base model:

```text
Qwen/Qwen2.5-Coder-0.5B-Instruct
```

The base model is downloaded through Hugging Face Transformers when required.

## Run the Application

From the project root, execute:

```bash
streamlit run interface/app.py
```

Streamlit will provide a local browser address for the application.

## Research Findings

The project investigates how fine-tuning a small language model using QLoRA affects code generation and code-analysis performance.

The evaluation considers:
- Exact Match
- Code Similarity
- Syntax Validity
- Average Inference Latency

The results highlight the trade-offs between code similarity, syntactic correctness, and inference performance when adapting a small language model for code-related tasks.

## Limitations

- The model may produce incorrect or incomplete code.
- Generated code should be reviewed and tested before use.
- Fine-tuned model weights are not included in the public repository.
- Local inference performance depends on available hardware.
- Evaluation metrics do not independently establish functional correctness.

## Future Scope

- Improve syntax and functional correctness.
- Expand the training dataset.
- Improve debugging and automated repair capabilities.
- Optimize inference latency.
- Extend support to additional programming languages.
- Introduce more comprehensive automated testing.

## Author

**Turisha Preetam Phalke**  
B.Tech – Computer Science and Engineering (AI & ML)  
MIT Vishwaprayag University

---

*CodeFix AI — Context-Aware Code Analysis and Automated Repair Using Fine-Tuned Small Language Models.*