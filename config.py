"""Project settings. Edit the FILTER_* values only after instructor approval."""
import os
import secrets

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.environ.get("EDS_DATA_PATH", os.path.join(DATA_DIR, "LLM-inference-benchmark-3.csv"))
CLEAN_PATH = os.path.join(DATA_DIR, "cleaned_data.csv")
OUT_STATIC = os.path.join(BASE_DIR, "outputs", "static")
OUT_ANIM = os.path.join(BASE_DIR, "outputs", "animations")
OUT_TABLES = os.path.join(BASE_DIR, "outputs", "tables")

# ---- Project identity ----
TOPIC_ID = "AIP-01"
TOPIC_NAME = "Inference Latency Spikes"
PROJECT_TITLE = "Inference Latency Variation Across Input Size and Models in LLM Serving Benchmarks"
DATASET_NAME = "LLM Inference Benchmark (rbgo/llm-inference-benchmark)"
DATASET_URL = "https://huggingface.co/datasets/rbgo/llm-inference-benchmark"
DATASET_LICENSE = "No license stated on the dataset page - confirm with the instructor before redistributing"

# ---- Unique filter + comparison groups ----
FILTER_LIBRARY = "vLLM"      # keep only this serving library (set to None for no library filter)
SHORT_INPUT_MAX = 200        # "Short input"  : input_length <= 200 tokens
LONG_INPUT_MIN = 1000        # "Long input"   : input_length >= 1000 tokens

# ---- Statistics conventions ----
DDOF = 1                     # sample variance / standard deviation
OUTLIER_IQR_K = 1.5          # Tukey fences: Q1 - k*IQR, Q3 + k*IQR
MIN_OBSERVATIONS = 30        # minimum cleaned rows required to run the analysis


def get_secret_key(instance_path):
    """SECRET_KEY comes from the environment, else from a generated file in instance/ (never committed)."""
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    key_file = os.path.join(instance_path, "secret.key")
    if not os.path.exists(key_file):
        with open(key_file, "w") as fh:
            fh.write(secrets.token_hex(32))
    with open(key_file) as fh:
        return fh.read().strip()
