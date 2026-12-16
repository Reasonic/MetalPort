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
    "3dc6d404ade07313ec0ae784c186a200d3657db0e5e722bad379a779a0cb79c5":
        ("radius-4 correlation", "correlate4 as FunctionCorrelation, Correlation4 as ModuleCorrelation"),
    "e97bae31798d02d2980688a169623352017a5da88dbf7937e3b9fbc753e89944":
        ("bilinear forward splatting", "softsplat, softsplat_func"),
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


# The native module has a generic name. Check its build recipe, binding and
# implementation together. No setup.py is ever imported or executed.
SAMPLER_PAIR = ("ece57524d981f4ed46ed75b351554906a8f26b8151af9fac01631b8f0f31bac4",
                "35582e9208b35c8a033d2dd57a8deca565eeb9ffe1995aa97d4b73a0dc805e54")
_PACKAGES = {
    "corr_sampler": ("metalport.corr_sample", {
        "setup.py":"30f104606a9054d7db2d806a5a40b41f760aa6ac671cc287053f1fe94bc172e6",
        "sampler.cpp":SAMPLER_PAIR[0], "sampler_kernel.cu":SAMPLER_PAIR[1],
    })
}


def packaged(name,root):
    if root is None or name not in _PACKAGES:
        return None
    module, files = _PACKAGES[name]
    try:
        # Only direct build directories. Refuse ambiguous, changed or linked sources.
        dirs = [root, *(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())]
        candidates = [d for d in dirs if all((d/file).is_file() for file in files)]
        if len(candidates)!=1:
            return None
        for filename,expected in files.items():
            path = candidates[0]/filename
            if (path.is_symlink() or path.stat().st_size>2**20 or
                    sha256(path.read_bytes()).hexdigest()!=expected):
                return None
        return module
    except OSError:
        return None
