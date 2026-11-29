
import re
import pandas as pd


def extract_f15(text, max_length=20):

    if pd.isna(text):
        text = ""
    else:
        text = str(text)

    # Extract Arabic and other alphabetic words
    words = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)

    if not words:
        return [0.0] * (max_length + 1)

    word_lengths = [len(word) for word in words]
    total_words = len(word_lengths)

    frequencies = []

    for length in range(1, max_length + 1):
        count = word_lengths.count(length)
        frequencies.append(count / total_words)

    over_max_frequency = sum(
        length > max_length for length in word_lengths
    ) / total_words

    return frequencies + [over_max_frequency]


def extract_f15_dataframe(text_series, max_length=20):

    rows = text_series.apply(
        lambda text: extract_f15(text, max_length)
    )

    column_names = [
        f"f15_length_{i}_freq"
        for i in range(1, max_length + 1)
    ]

    column_names.append(
        f"f15_length_over_{max_length}_freq"
    )

    return pd.DataFrame(
        rows.tolist(),
        index=text_series.index,
        columns=column_names
    )
