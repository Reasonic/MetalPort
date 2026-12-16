"""Identify reviewed, self-contained extension modules, independent of their paths."""
from hashlib import sha256
from io import StringIO
import tokenize


def fingerprint(source):
    """Ignore comments, blank lines and indentation width, keep all executable tokens."""
    digest = sha256()
    for tok in tokenize.generate_tokens(StringIO(source).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER):
            continue
        kind = tokenize.tok_name[tok.type]
        value = "" if kind in ("NEWLINE", "INDENT", "DEDENT") else tok.string
        digest.update(f"{kind}:{len(value)}:{value}".encode())
    return digest.hexdigest()


# Only replace a whole module whose executable content has been reviewed.
# The keys describe kernel implementations, never the caller or its weights.
_KERNELS = {
    "ae9fbb3d0a1982595186be921b9c7be78d5a603a123cc5f82490b7bf07d7300f":
        ("dilated radius-10 correlation", "correlate10 as FunctionCorrelation, Correlation10 as ModuleCorrelation"),
    "7cd2bb109bc9964713d67f706622239c2a2004151a60adecdd688cf6c5ad8e9b":
        ("radius-4 correlation", "correlate4 as FunctionCorrelation, Correlation4 as ModuleCorrelation"),
    "b46715523b9c95e041f97550a9536a1dd8d77edbf66355392d786371a6f1a638":
        ("strided radius-3 correlation", "correlate3 as FunctionCorrelation, Correlation3 as ModuleCorrelation"),
    "8e76f1aa613762d7bdc6403fa290735b35084e4378249d2e99ea05b8a494a094":
        ("adaptive separable convolution", "Separable as sepconv_func"),
}


def extension(source):
    if "cupy" not in source or "RawKernel" not in source:
        return None
    try:
        return _KERNELS.get(fingerprint(source))
    except (tokenize.TokenError, SyntaxError):
        return None  # Let the ordinary parser report malformed source.


# Pin both the Python build recipe and the native code. A reused extension
# name or a loader with a different kernel must never select this adapter.
_FIR_FILES = {
    "anti_alias_activation_cuda.cu": "e3fa60fbf80fd95cad6f05dd605c85393b6539d6684502a56b64c348c655de7d",
    "anti_alias_activation.cpp": "222ce6cd687fdc1d541a4bedbf5f3578f321bc2649996b2747ebc60ddd2e1d8e",
    "type_shim.h": "3e32f2fec72b2b6749389acd64c336b2932a3764b686634c696af8151df0e38c",
    "compat.h": "39e530d6d9cf5eda60c25b899cf0ba87c70cdca3424de7cb1716adad8f212388",
}


def filtered_activation_loader(path, source):
    if "cpp_extension.load" not in source:
        return False
    try:
        if fingerprint(source) != "bb34791934a979eb9df6861df9a970cb2a08fabdb362dea2428b6a9d7f7f62e7":
            return False
        return all(sha256((path.parent / fn).read_bytes()).hexdigest() == digest
                   for fn, digest in _FIR_FILES.items())
    except (OSError, tokenize.TokenError, SyntaxError):
        return False
