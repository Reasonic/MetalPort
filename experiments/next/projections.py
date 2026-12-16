"""Join compatible output rows once. Keep separate output widths for GQA."""
from copy import copy
from itertools import accumulate


class PackedProjections:
    """One call for multiple linear projections of the same input.

    Accepts metalport.mlx_ops.Linear instances with identical input format.
    Row concatenation preserves the quantized codes, scales and offsets.
    """
    def __init__(self, backend, *layers):
        if len(layers) < 2:
            raise ValueError("At least two projections required")
        first = layers[0]

        def signature(layer):
            return (type(layer), layer.width, layer.group_size, layer.bias is None,
                    None if layer.bias is None else layer.bias.dtype,
                    tuple((p.dtype, p.shape[1:]) for p in layer.params))

        if any(signature(layer) != signature(first) for layer in layers[1:]):
            raise ValueError("Incompatible projection types, input widths, groups or biases")
        widths = [layer.params[0].shape[0] for layer in layers]
        for layer, width in zip(layers, widths):
            if (width <= 0 or any(p.shape[0] != width for p in layer.params)
                    or (layer.bias is not None and layer.bias.shape != (width,))):
                raise ValueError("Inconsistent projection rows")
        self._backend = backend
        self._cuts = list(accumulate(widths[:-1]))
        self.linear = copy(first)
        self.linear.params = tuple(backend.concatenate(list(parts), axis=0)
                                   for parts in zip(*(layer.params for layer in layers)))
        arrays = list(self.linear.params)
        if first.bias is not None:
            self.linear.bias = backend.concatenate([layer.bias for layer in layers], axis=0)
            arrays.append(self.linear.bias)
        backend.eval(*arrays)

    def __call__(self, x):
        return tuple(self._backend.split(self.linear(x), self._cuts, axis=-1))


def dense_chunks(x, *, rows, fence_interval, project, combine, attend, finish, evaluate):
    """Compute each QKV chunk once and retain all keys/values for every query.

    The callbacks isolate normalization, positions, head layout and attention
    semantics. Materializing more chunks at once can raise peak memory.
    """
    if rows < 1 or fence_interval < 1 or x.shape[1] < 1:
        raise ValueError("Expected positive rows, sequence length and scheduling interval")
    queries, keys, values = [], [], []
    starts = range(0, x.shape[1], rows)
    pending = []
    for i, start in enumerate(starts, 1):
        q, k, v = project(x[:, start:start + rows], start)
        queries.append(q)
        keys.append(k)
        values.append(v)
        pending.extend((q, k, v))
        if i % fence_interval == 0 or i == len(starts):
            evaluate(*pending)
            pending.clear()
    del q, k, v
    k, v = combine(keys), combine(values)
    evaluate(k, v)
    del keys, values
    results = []
    for i, start in enumerate(starts, 1):
        out = attend(queries[i-1], k, v)
        results.append(finish(x[:, start:start + rows], out))
        queries[i-1] = None
        pending.append(results[-1])
        if i % fence_interval == 0 or i == len(starts):
            evaluate(*pending)
            pending.clear()
    return results
