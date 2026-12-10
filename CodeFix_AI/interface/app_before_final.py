import ast
import os
import re
import sys
import time
import subprocess
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# -------------------- CONFIGURATION --------------------

st.set_page_config(page_title="CodeFix AI", page_icon="⚡", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
ADAPTER_DIR = PROJECT_DIR / "models" / "fine_tuned_model" / "checkpoint_epoch_1"

MAX_NEW_TOKENS = {
    "Debug & Repair": 256,
    "Code Review": 256,
    "Code Generation": 320,
    "Code Optimization": 256,
}

MODES = ["Debug & Repair", "Code Review", "Code Generation", "Code Optimization"]

SYSTEM_PROMPTS = {
    "Debug & Repair": (
        "You are CodeFix AI, a careful senior software debugging engineer. "
        "Find and repair the actual defect in the user's code. If the input has a syntax error, "
        "correct it. Preserve the original language, names, interfaces, and intended behaviour. "
        "Return the COMPLETE corrected program in one code block. Do not return the original "
        "faulty code unchanged. Do not add a long explanation."
    ),
    "Code Generation": (
        "You are CodeFix AI, an expert software engineer. Implement the user's requirements "
        "as a complete working program. Implement every requested function, initialize variables, "
        "handle important edge cases, and include imports and sample usage when useful. "
        "Do not leave TODO, pass, ellipsis, or placeholder implementations. Return one complete "
        "code block and no long explanation."
    ),
    "Code Review": (
        "You are CodeFix AI, a senior code reviewer. Review correctness, edge cases, security, "
        "performance, readability, and maintainability. Separate definite bugs from possible risks. "
        "Give concise findings and concrete fixes. Do not invent defects."
    ),
    "Code Optimization": (
        "You are CodeFix AI, a performance engineer. Improve efficiency while preserving intended "
        "behaviour, interfaces, and outputs. Avoid speculative micro-optimizations. Return the "
        "COMPLETE optimized program in one code block, followed by at most a brief note."
    ),
}

# -------------------- PAGE STYLE --------------------

st.markdown("""
<style>
.stApp {background:#0b1020;color:#f1f5f9;}
.block-container {max-width:1280px;padding-top:1.5rem;padding-bottom:2rem;}
.main-title {font-size:42px;font-weight:850;color:#f8fafc;}
.subtitle {color:#94a3b8;font-size:17px;margin-bottom:18px;}
div[data-testid="stMetric"] {background:#111a2e;border:1px solid #25324b;padding:14px;border-radius:12px;}
.stButton button[kind="primary"] {border-radius:10px;font-weight:700;}
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL LOADING / INFERENCE --------------------

@st.cache_resource(show_spinner=False)
def load_local_model():
    """Load the base Qwen model and the project's fine-tuned LoRA adapter once."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(f"Fine-tuned adapter folder not found: {ADAPTER_DIR}")
    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json is missing from: {ADAPTER_DIR}")
    if not (ADAPTER_DIR / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter_model.safetensors is missing from: {ADAPTER_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
    )
    base_model.to("cpu")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.to("cpu")
    model.eval()
    return model, tokenizer, torch


def extract_code(text):
    text = (text or "").strip()
    match = re.search(r"```(?:[A-Za-z0-9_+.#-]*)\s*\n?(.*?)```", text, flags=re.I | re.S)
    if match:
        return match.group(1).strip()
    text = re.sub(r"^\s*```(?:python|py)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def detect_language(request_text):
    text = (request_text or "").lower()
    patterns = [
        ("python", r"\bpython\b"),
        ("java", r"\bjava\b"),
        ("javascript", r"\b(javascript|node\.js)\b"),
        ("typescript", r"\btypescript\b"),
        ("c++", r"\bc\+\+\b"),
        ("csharp", r"\b(c#|csharp)\b"),
        ("sql", r"\bsql\b"),
        ("html", r"\bhtml\b"),
        ("css", r"\bcss\b"),
    ]
    for language, pattern in patterns:
        if re.search(pattern, text):
            return language
    return "python"


def build_prompt(user_text, mode):
    system_text = SYSTEM_PROMPTS[mode]
    # The Qwen base model is a code model; keep the task and user source clearly separated.
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text.strip()},
    ]


def call_local_model(user_text, mode):
    model, tokenizer, torch = load_local_model()
    messages = build_prompt(user_text, mode)

    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
        )
    except Exception:
        # Fallback for tokenizers without a usable chat template.
        prompt = (
            f"### Instruction:\n{SYSTEM_PROMPTS[mode]}\n\n"
            f"### User input:\n{user_text.strip()}\n\n### Response:\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)

    inputs = {key: value.to("cpu") for key, value in inputs.items()}
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS[mode],
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - started
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, elapsed


def validate_python(code):
    if not code or not code.strip():
        return False, "The model did not return code."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"Python syntax error on line {exc.lineno}: {exc.msg}"
    empty_functions = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if len(node.body) == 1 and (
                isinstance(node.body[0], ast.Pass)
                or (
                    isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and node.body[0].value.value is Ellipsis
                )
            ):
                empty_functions.append(node.name)
    if empty_functions:
        return False, "Empty function bodies detected: " + ", ".join(empty_functions)
    return True, "Python syntax is valid; no empty function stubs were detected."


def repair_simple_missing_colon(code):
    """Apply only a narrow, deterministic fix for a missing suite colon."""
    try:
        ast.parse(code)
        return code, False
    except SyntaxError as exc:
        if exc.msg != "expected ':'" or not exc.lineno:
            return code, False

        lines = code.splitlines()
        index = exc.lineno - 1
        if index < 0 or index >= len(lines):
            return code, False

        line = lines[index]
        stripped = line.strip()
        suite_starters = (
            "def ", "async def ", "class ", "if ", "elif ", "else",
            "for ", "while ", "try", "except", "finally", "with ",
        )
        if stripped.startswith(suite_starters) and not stripped.endswith(":"):
            lines[index] = line.rstrip() + ":"
            repaired = "\n".join(lines)
            try:
                ast.parse(repaired)
                return repaired, True
            except SyntaxError:
                return code, False
    return code, False


def generate_response(user_text, mode):
    raw_text, elapsed = call_local_model(user_text, mode)
    language = detect_language(user_text)
    text = raw_text if mode == "Code Review" else extract_code(raw_text)

    deterministic_note = ""
    if mode == "Debug & Repair" and language == "python":
        text, did_repair = repair_simple_missing_colon(text)
        if did_repair:
            deterministic_note = "A simple missing Python suite colon was corrected automatically."

    if mode == "Code Review":
        valid, validation = True, "Review generated. Review the findings before applying changes."
    elif language == "python":
        valid, validation = validate_python(text)
    else:
        valid, validation = bool(text.strip()), (
            f"Output received for {language}. Python AST validation is not applicable."
        )

    return {
        "text": text,
        "raw_text": raw_text,
        "elapsed": elapsed,
        "model": "Qwen2.5-Coder-0.5B + fine-tuned QLoRA adapter (CPU)",
        "language": language,
        "valid": valid,
        "validation": validation,
        "deterministic_note": deterministic_note,
    }

# -------------------- STATIC REVIEW --------------------

def static_python_review(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"Syntax error on line {exc.lineno}: {exc.msg}"]

    findings = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "eval":
                findings.append(f"Line {node.lineno}: eval() can execute dynamically supplied expressions.")
            self.generic_visit(node)

        def visit_ExceptHandler(self, node):
            if node.type is None:
                findings.append(f"Line {node.lineno}: bare except may hide unexpected errors.")
            self.generic_visit(node)

        def visit_Subscript(self, node):
            if isinstance(node.slice, ast.Constant) and node.slice.value == "id":
                findings.append(f"Line {node.lineno}: direct ['id'] access may raise KeyError.")
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings

# -------------------- RESTRICTED PYTHON RUNTIME CHECK --------------------

SAFE_IMPORT_ROOTS = {
    "math", "statistics", "collections", "itertools", "functools",
    "operator", "re", "json", "decimal", "fractions", "datetime",
    "time", "random", "string", "heapq", "bisect", "typing",
}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "input", "__import__"}
BLOCKED_MODULES = {
    "os", "sys", "subprocess", "socket", "requests", "urllib", "http",
    "ftplib", "pathlib", "shutil", "glob", "tempfile", "ctypes",
    "multiprocessing", "threading",
}


def runtime_safety_check(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"Syntax error on line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
            for name in names:
                if name in BLOCKED_MODULES or name not in SAFE_IMPORT_ROOTS:
                    return False, f"Execution blocked: import of '{name}' is not allowed."
        elif isinstance(node, ast.ImportFrom):
            name = (node.module or "").split(".")[0]
            if name in BLOCKED_MODULES or name not in SAFE_IMPORT_ROOTS:
                return False, f"Execution blocked: import from '{name}' is not allowed."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return False, f"Execution blocked: call to '{node.func.id}()' is not allowed."
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "Execution blocked: dunder attribute access is not allowed."
        elif isinstance(node, ast.Name) and node.id in {"globals", "locals", "vars", "breakpoint"}:
            return False, f"Execution blocked: use of '{node.id}' is not allowed."
    return True, "Passed the conservative static safety check."


def run_python_restricted(source, timeout_seconds=4):
    safe, message = runtime_safety_check(source)
    if not safe:
        return {"status": "blocked", "message": message, "stdout": "", "stderr": ""}

    with tempfile.TemporaryDirectory(prefix="codefix_test_") as temp_dir:
        script_path = Path(temp_dir) / "generated_test.py"
        script_path.write_text(source, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            return {
                "status": "passed" if completed.returncode == 0 else "failed",
                "message": f"Program exited with return code {completed.returncode}.",
                "stdout": completed.stdout[-12000:],
                "stderr": completed.stderr[-12000:],
            }
        except subprocess.TimeoutExpired:
            return {
                "status": "timeout",
                "message": f"Execution stopped after {timeout_seconds} seconds.",
                "stdout": "",
                "stderr": "",
            }

# -------------------- SESSION STATE --------------------

for key, default in {
    "codefix_result": None,
    "codefix_prompt": "",
    "codefix_mode": "",
    "runtime_result": None,
    "runtime_confirmed": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# -------------------- HEADER / SIDEBAR --------------------

st.markdown('<div class="main-title">⚡ CodeFix AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Context-Aware Code Analysis and Automated Repair</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚡ CodeFix AI")
    st.markdown("---")
    mode = st.radio("Select Workspace", MODES, key="codefix_mode_selector")
    st.markdown("---")
    st.subheader("Inference Model")
    st.selectbox(
        "Choose model",
        ["Fine-tuned local model — Qwen2.5-Coder-0.5B"],
        disabled=True,
    )
    st.caption("Local CPU inference using your fine-tuned LoRA adapter.")
    st.markdown("---")
    st.subheader("Research Model")
    st.write("Qwen2.5-Coder-0.5B + fine-tuned QLoRA adapter")
    st.caption(f"Adapter: {ADAPTER_DIR.relative_to(PROJECT_DIR) if ADAPTER_DIR.exists() else ADAPTER_DIR}")
    st.caption("First run downloads the base model if it is not already cached.")
    st.markdown("---")
    st.caption("CodeFix AI | Academic Project 2026")

# -------------------- DASHBOARD --------------------

m1, m2, m3 = st.columns(3)
m1.metric("Primary Engine", "Local Qwen")
m2.metric("Research Model", "Qwen 0.5B + LoRA")
m3.metric("Generation", "CPU inference")
st.markdown("---")

# -------------------- USER INPUT --------------------

examples = {
    "Debug & Repair": """def add(a, b)
    return a + b

print(add(5, 3))""",
    "Code Review": """def get_user(users, user_id):
    for user in users:
        if user["id"] == user_id:
            return user""",
    "Code Generation": (
        "Create a Python student records program with functions to add a student, "
        "calculate average marks, find the topper, and handle an empty student list. "
        "Include sample data and print the results."
    ),
    "Code Optimization": """def find_duplicates(items):
    duplicates = []
    for item in items:
        if items.count(item) > 1 and item not in duplicates:
            duplicates.append(item)
    return duplicates""",
}

st.subheader(mode)
st.info(
    "Enter code or a programming request. CodeFix AI uses your fine-tuned local Qwen adapter, "
    "then checks Python syntax. Runtime execution is optional and requires a separate confirmation."
)

user_text = st.text_area(
    "Your code or programming request",
    value=examples[mode],
    height=260,
    key="codefix_user_input",
)

if st.button("⚡ Run CodeFix AI", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter code or a programming request.")
    else:
        try:
            with st.spinner("Loading the fine-tuned Qwen model and generating your result..."):
                result = generate_response(user_text, mode)
            st.session_state.codefix_result = result
            st.session_state.codefix_prompt = user_text
            st.session_state.codefix_mode = mode
            st.session_state.runtime_result = None
            st.session_state.runtime_confirmed = False
            st.rerun()
        except Exception as exc:
            st.error("CodeFix AI could not complete the request.")
            st.exception(exc)

# -------------------- PERSISTENT RESULTS --------------------

result = st.session_state.codefix_result
if result and st.session_state.codefix_mode == mode:
    st.markdown("---")
    st.subheader("CodeFix AI Output")

    if mode == "Code Review":
        st.markdown(result["text"] or "No review response was returned.")
        local_findings = static_python_review(st.session_state.codefix_prompt)
        if local_findings:
            with st.expander("Additional local Python static checks", expanded=True):
                for finding in local_findings:
                    st.warning(finding)
    else:
        st.code(result["text"] or "# No code was returned", language=result.get("language", "python"))
        if result.get("valid"):
            st.success(result.get("validation", "Validation passed."))
        else:
            st.warning(result.get("validation", "Validation needs attention."))
        if result.get("deterministic_note"):
            st.info(result["deterministic_note"])

        if result.get("text") and result.get("language") == "python":
            st.markdown("#### Optional runtime check")
            st.warning(
                "Only execute code you have reviewed and trust. This runner uses a temporary folder "
                "and a timeout, but it is NOT a complete OS-level security sandbox."
            )
            confirmed = st.checkbox(
                "I have reviewed this code and want to execute it.",
                key="runtime_confirmed",
            )
            if confirmed:
                if st.button("▶ Run generated Python code", key="run_generated_code"):
                    with st.spinner("Running the reviewed code..."):
                        st.session_state.runtime_result = run_python_restricted(result["text"])
                    st.rerun()

            runtime_result = st.session_state.runtime_result
            if runtime_result:
                if runtime_result["status"] == "passed":
                    st.success(runtime_result["message"])
                elif runtime_result["status"] in ("blocked", "timeout"):
                    st.warning(runtime_result["message"])
                else:
                    st.error(runtime_result["message"])
                if runtime_result["stdout"]:
                    st.text_area("Program output", runtime_result["stdout"], height=120)
                if runtime_result["stderr"]:
                    st.text_area("Runtime errors", runtime_result["stderr"], height=120)

    filename = {
        "Debug & Repair": "codefix_repaired.py",
        "Code Generation": "codefix_generated.py",
        "Code Optimization": "codefix_optimized.py",
        "Code Review": "codefix_review.txt",
    }[mode]
    st.download_button(
        "⬇ Download output",
        data=result["text"],
        file_name=filename,
        mime="text/plain",
        use_container_width=True,
        key="download_current_result",
    )

    a, b = st.columns(2)
    a.metric("Processing Time", f'{result["elapsed"]:.2f} seconds')
    b.metric("Model Used", result["model"])
    st.caption(
        "Syntax validation does not prove functional correctness. Review and test all generated code."
    )

# -------------------- FOOTER --------------------

st.markdown("---")
st.caption(
    "CodeFix AI | Fine-tuned Qwen local inference | Syntax validation | Optional reviewed runtime check"
)
