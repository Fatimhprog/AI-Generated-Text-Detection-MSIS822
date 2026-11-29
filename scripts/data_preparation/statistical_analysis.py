class StatisticalFeatures:

    def avg_word_length(self, text):
        words = str(text).split()
        if not words:
            return 0
        return sum(len(word) for word in words) / len(words)

    def avg_sentence_length(self, text):
        words = str(text).split()
        if not words:
            return 0
        return len(words)

    def ttr(self, text):
        words = str(text).split()
        if not words:
            return 0
        return len(set(words)) / len(words)

    def extract_all(self, text):
        return {
            "avg_word_length": self.avg_word_length(text),
            "avg_sentence_length": self.avg_sentence_length(text),
            "ttr": self.ttr(text)
        }
