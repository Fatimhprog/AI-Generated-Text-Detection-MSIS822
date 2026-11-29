import math
import re
import pandas as pd
from collections import Counter


DIACRITICS_PATTERN = re.compile(r"[\u064B-\u065F\u0670]")

def calculate_diacritic_entropy(text):
    
    if pd.isna(text):
        return 0.0

    marks = DIACRITICS_PATTERN.findall(str(text))

    if not marks:
        return 0.0

    counts = Counter(marks)
    total = len(marks)

    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)

    return entropy


def extract_f103_dataframe(text_series):

    result = text_series.apply(calculate_diacritic_entropy).to_frame(
        name="f103_diacritic_entropy"
    )

    texts_with_diacritics = text_series.fillna("").astype(str).apply(
        lambda text: bool(DIACRITICS_PATTERN.search(text))
    ).sum()

    print(f"Feature extracted for {len(result):,} texts.")
    print(f"Texts containing diacritics: {texts_with_diacritics:,}")
    print(f"Texts without diacritics: {len(result) - texts_with_diacritics:,}")

    return result
