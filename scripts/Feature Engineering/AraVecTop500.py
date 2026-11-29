

import re
import pandas as pd
from gensim.models import Word2Vec


def extract_f59_dataframe(text_series, model_path="wikipedia_sg_300", top_n=500):
    
    model = Word2Vec.load(model_path)
    top_words = set(model.wv.index_to_key[:top_n])

    def count_words(text):
        if pd.isna(text):
            return 0
        words = re.findall(r"\w+", str(text).lower())
        return sum(1 for word in words if word in top_words)

    result = text_series.apply(count_words).to_frame(
        name=f"f59_top{top_n}_aravec"
    )

    print(f"Model vocabulary size: {len(model.wv):,}")
    print(f"Number of selected vocabulary words: {len(top_words)}")
    print(f"Feature extracted for {len(result):,} abstracts.")

    return result
