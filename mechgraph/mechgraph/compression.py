"""Conservative prompt budget without a bundled vendor tokenizer or download."""


def tokens(text):
    # The method's byte fallback is deliberately conservative. This value is
    # a pre-dispatch bound; billed token counts come only from provider usage.
    return len(text.encode("utf-8")) + 4
