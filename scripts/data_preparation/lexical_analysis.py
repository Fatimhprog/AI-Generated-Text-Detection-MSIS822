import re
import pandas as pd
from collections import Counter


class LexicalAnalysis:

    def __init__(self):

        self.function_words = [
            "في", "من", "على", "إلى", "عن",
            "أن", "إن", "ثم", "كما", "حيث",
            "و", "أو", "مع", "هذا", "هذه"
        ]

        self.punctuation_marks = [
            ".", ",", "،", ";", ":", "!",
            "؟", "(", ")", '"'
        ]

    # Function Words Analysis
    def function_word_count(self, text):

        words = str(text).split()

        return sum(
            1 for word in words
            if word in self.function_words
        )

    # Punctuation Analysis
    def punctuation_count(self, text):

        return len(
            re.findall(
                r"[.,،;:!?؟()\"]",
                str(text)
            )
        )

    # Top Terms Analysis
    def extract_terms(self, text):

        return re.findall(
            r"[\u0621-\u064A]+",
            str(text)
        )

    def analyze(self, model_df):

        df = model_df.copy()

        df["function_word_count"] = df[
            "normalized_text"
        ].apply(
            self.function_word_count
        )

        df["punctuation_count"] = df[
            "normalized_text"
        ].apply(
            self.punctuation_count
        )

        summary = df.groupby("label")[
            [
                "function_word_count",
                "punctuation_count"
            ]
        ].mean()

        return df, summary

    def top_terms(
        self,
        model_df,
        top_n=20
    ):

        results = {}

        for label in model_df["label"].unique():

            texts = model_df.loc[
                model_df["label"] == label,
                "normalized_text"
            ]

            words = []

            for text in texts:

                words.extend(
                    self.extract_terms(text)
                )

            results[label] = Counter(
                words
            ).most_common(top_n)

        return results