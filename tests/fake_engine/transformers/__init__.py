"""A stand-in for transformers in the tests: a prompt has one token per word, and a picture
adds 100."""


class _Counter:  # pylint: disable=too-few-public-methods
    def __call__(self, text, images=None):
        if isinstance(text, list):
            return {"input_ids": [[0] * (len(text[0].split()) + (100 if images else 0))]}
        return {"input_ids": [0] * len(text.split())}


class AutoTokenizer:  # pylint: disable=too-few-public-methods
    @staticmethod
    def from_pretrained(model, **kwargs):  # pylint: disable=unused-argument
        return _Counter()


class AutoProcessor(AutoTokenizer):  # pylint: disable=too-few-public-methods
    pass
