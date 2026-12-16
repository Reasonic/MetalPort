"""Single-user, serial inference with bounded, session-local prompt reuse."""
from threading import Lock

from metalport.resident import ResidentCache


class ResidentGenerator:
    """Construct one instance per frozen set of weights and encoder settings.

    encode returns a read-only input for infer. All mutable inference state
    (RNG, attention caches, scheduler history) belongs to the request.
    No prompts, model objects or outputs are persisted to disk.
    """

    def __init__(self, *, encode, load_model, infer, load_decoder, decode):
        self._encode = encode
        self._load_model = load_model
        self._infer = infer
        self._load_decoder = load_decoder
        self._decode = decode
        self._cache = ResidentCache("prompt", "model", "decoder")
        self._busy = Lock()
        self._closed = False

    def __call__(self, prompt, **request):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Use a separate session for concurrent generation")
        try:
            if self._closed:
                raise RuntimeError("Session closed")
            context, text_hit = self._cache.get("prompt", prompt, lambda: self._encode(prompt))
            model, model_hit = self._cache.get("model", None, self._load_model)
            latent = self._infer(model, context, **request)
            decoder, decoder_hit = self._cache.get("decoder", None, self._load_decoder)
            result = self._decode(decoder, latent, **request)
            return result, dict(prompt=text_hit, model=model_hit, decoder=decoder_hit)
        except BaseException:
            # A partial forward may leave mutable state in any loaded module.
            self._cache.clear()
            raise
        finally:
            self._busy.release()

    def close(self):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Cannot close an active session")
        try:
            self._cache.clear()
            self._closed = True
        finally:
            self._busy.release()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Session closed")
        return self

    def __exit__(self, *exc):
        self.close()
