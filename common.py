"""Shared helpers; no external data, secrets or services required in offline mode."""
import json
import os
import urllib.request
from urllib.parse import urlparse
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

SEED = 42

def classification_metrics(y, probability, threshold):
    y = np.asarray(y)
    pred = np.asarray(probability) >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "test_count": int(len(y)),
        "positive_rate": float(y.mean()),
    }

def choose_threshold(y_val, probability, min_recall=0.7):
    """Choose threshold on validation only; maximize precision among feasible recall."""
    candidates = []
    for threshold in np.arange(.10, .91, .025):
        m = classification_metrics(y_val, probability, threshold)
        candidates.append(m)
    valid = [m for m in candidates if m["recall"] >= min_recall]
    return (max(valid, key=lambda x: (x["precision"], x["f1"])) if valid
            else max(candidates, key=lambda x: x["f1"]))["threshold"]

def local_llm_json(prompt, schema_hint):
    """Use a user-started, local Ollama server only. No credentials or external data."""
    model = os.environ.get("AI_LAB_OLLAMA_MODEL")
    if not model:
        raise RuntimeError("Set AI_LAB_OLLAMA_MODEL to an installed Ollama model.")
    url = os.environ.get("AI_LAB_OLLAMA_URL", "http://127.0.0.1:11434")
    p = urlparse(url)
    if p.scheme != "http" or p.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Only a local Ollama server is accepted.")
    if p.username or p.password or p.query or p.fragment:
        raise ValueError("Invalid local Ollama URL.")
    payload = {"model": model, "prompt": prompt + "\nReturn only JSON: " + schema_hint,
               "format": "json", "stream": False, "options": {"temperature": 0}}
    req = urllib.request.Request(url.rstrip("/") + "/api/generate",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(json.loads(r.read())["response"])

def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [json_ready(x) for x in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
