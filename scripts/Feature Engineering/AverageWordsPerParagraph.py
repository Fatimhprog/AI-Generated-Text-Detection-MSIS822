
import pandas as pd

def extract_f37(text):
    if pd.isna(text):
        return 0.0

    text = str(text)

    paragraphs = [
        p.strip()
        for p in text.split('\n')
        if p.strip()
    ]

    if not paragraphs:
        return 0.0

    word_counts = [
        len(p.split())
        for p in paragraphs
    ]

    return sum(word_counts) / len(word_counts)


def extract_f37_dataframe(text_series):
    return pd.DataFrame({
        'f37_avg_words_per_paragraph':
            text_series.apply(extract_f37)
    })
