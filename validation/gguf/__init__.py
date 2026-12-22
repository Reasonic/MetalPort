"""Keep the original validation.gguf module commands working from a checkout."""

from metalport import gguf

__path__.extend(gguf.__path__)
