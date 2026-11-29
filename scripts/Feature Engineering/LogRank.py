
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm.auto import tqdm

MODEL_NAME = "aubmindlab/aragpt2-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.eval()
model.to("cpu")


def extract_f81(text, max_length=256):
    if pd.isna(text) or not str(text).strip():
        return 0.0

    inputs = tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    )

    input_ids = inputs["input_ids"]

    if input_ids.shape[1] < 2:
        return 0.0

    with torch.no_grad():
        logits = model(input_ids).logits

    predictions = logits[:, :-1, :]
    actual_tokens = input_ids[:, 1:]

    actual_scores = predictions.gather(
        dim=2,
        index=actual_tokens.unsqueeze(-1)
    )

    ranks = (
        predictions > actual_scores
    ).sum(dim=2) + 1

    return ranks.float().mean().item()


def extract_f81_dataframe(text_series, batch_size=50):
    results = []

    for start in tqdm(
        range(0, len(text_series), batch_size),
        desc="Extracting f81"
    ):
        batch = text_series.iloc[start:start + batch_size]

        batch_results = [
            extract_f81(text)
            for text in batch
        ]

        results.extend(batch_results)

    return pd.DataFrame({
        "f81_logrank": results
    })
