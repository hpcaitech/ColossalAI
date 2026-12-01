__all__ = ["get_test_tokenizer"]


def __getattr__(name):
    if name == "get_test_tokenizer":
        from .tokenizer import get_test_tokenizer

        return get_test_tokenizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
