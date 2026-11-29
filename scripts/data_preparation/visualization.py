import os
import re
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
import arabic_reshaper
from bidi.algorithm import get_display
from sklearn.feature_extraction.text import CountVectorizer


class Visualization:

    # 1. Statistical Features Comparison
    def plot_statistics(self, summary):

        summary.plot(kind="bar", figsize=(10, 5))

        plt.title("Statistical Features Comparison")
        plt.xlabel("Text Class")
        plt.ylabel("Average Value")
        plt.xticks(rotation=0)

        plt.tight_layout()
        plt.show()

    # 2. Top Frequent Words
    def plot_top_words(self, model_df, n=10):

        for label in model_df["label"].unique():

            texts = model_df.loc[
                model_df["label"] == label,
                "normalized_text"
            ]

            words = []

            for text in texts:
                words.extend(
                    re.findall(r"\w+", str(text))
                )

            top_words = Counter(words).most_common(n)

            word_list = [item[0] for item in top_words]
            frequencies = [item[1] for item in top_words]

            plt.figure(figsize=(10, 5))
            plt.bar(word_list, frequencies)

            plt.title(f"Top {n} Words - {label}")
            plt.xlabel("Words")
            plt.ylabel("Frequency")

            plt.xticks(rotation=45)

            plt.tight_layout()
            plt.show()

    # 3. N-Grams
    def plot_ngrams(self, model_df, n=2, top_k=10):

        for label in model_df["label"].unique():

            texts = model_df.loc[
                model_df["label"] == label,
                "normalized_text"
            ].fillna("").astype(str)

            vectorizer = CountVectorizer(
                ngram_range=(n, n),
                token_pattern=r"(?u)\b\w+\b"
            )

            try:
                matrix = vectorizer.fit_transform(texts)

            except ValueError:

                print(
                    f"No {n}-grams found for {label}"
                )
                continue

            frequencies = matrix.sum(axis=0).A1
            phrases = vectorizer.get_feature_names_out()

            order = frequencies.argsort()[::-1][:top_k]

            plt.figure(figsize=(10, 5))
            plt.bar(
                phrases[order],
                frequencies[order]
            )

            plt.title(
                f"Top {top_k} {n}-word Phrases - {label}"
            )
            plt.xlabel("Phrases")
            plt.ylabel("Frequency")

            plt.xticks(
                rotation=45,
                ha="right"
            )

            plt.tight_layout()
            plt.show()

    # 4. Word Cloud
    def plot_wordclouds(self, model_df):

        font_path = r"C:\Windows\Fonts\arial.ttf"

        if not os.path.exists(font_path):
            raise FileNotFoundError(
                "Arabic font not found."
            )

        for label in model_df["label"].unique():

            texts = model_df.loc[
                model_df["label"] == label,
                "normalized_text"
            ].dropna().astype(str)

            words = []

            for text in texts:

                words.extend(
                    re.findall(
                        r"[\u0621-\u064A]+",
                        text
                    )
                )

            word_counts = Counter(words)

            if not word_counts:

                print(
                    f"No Arabic words found for {label}"
                )
                continue

            frequencies = {}

            for word, count in word_counts.items():

                reshaped_word = (
                    arabic_reshaper.reshape(word)
                )

                display_word = (
                    get_display(
                        reshaped_word
                    )
                )

                frequencies[
                    display_word
                ] = count

            cloud = WordCloud(
                font_path=font_path,
                width=1200,
                height=600,
                background_color="white",
                max_words=100
            ).generate_from_frequencies(
                frequencies
            )

            plt.figure(figsize=(12, 6))

            plt.imshow(
                cloud,
                interpolation="bilinear"
            )

            plt.title(
                f"Word Cloud - {label}"
            )

            plt.axis("off")

            plt.tight_layout()
            plt.show()