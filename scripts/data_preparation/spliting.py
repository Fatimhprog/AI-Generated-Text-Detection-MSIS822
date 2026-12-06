import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
papers = load_dataset(
    "KFUPM-JRCAI/arabic-generated-abstracts",
    split="from_title_and_content"
).to_pandas()

papers.index.name = "paper_id"
papers = papers.reset_index()

train_papers, remaining_papers = train_test_split(
    papers, test_size=0.30, random_state=42
)

val_papers, test_papers = train_test_split(
    remaining_papers, test_size=0.50, random_state=42
)

def prepare_texts(paper_split):
    text_columns = [
        "original_abstract",
        "allam_generated_abstract",
        "jais_generated_abstract",
        "llama_generated_abstract",
        "openai_generated_abstract",
    ]

    texts = paper_split.melt(
        id_vars="paper_id",
        value_vars=text_columns,
        var_name="source",
        value_name="raw_text",
    )
    texts["label"] = texts["source"].eq("original_abstract").map(
        {True: "human", False: "AI-generated"}
    )
    return texts[["paper_id", "raw_text", "label"]]

train_df = prepare_texts(train_papers)
val_df = prepare_texts(val_papers)
test_df = prepare_texts(test_papers)

for name, split_df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df),
]:
    print(f"{name}: {split_df['paper_id'].nunique()} papers, {len(split_df)} texts")