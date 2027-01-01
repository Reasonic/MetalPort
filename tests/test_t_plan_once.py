"""llama.cpp plans its graphs again after every llama_set_embeddings_layer_inp, also when nothing changes. The DFlash2 plugin must only call it for a change."""
from pathlib import Path

SOURCE = (Path(__file__).parents[1] / "metalport/gguf/dflash2.h").read_text()


def test_an_unchanged_setting_asks_for_no_new_plan():
    body = SOURCE[SOURCE.index("    void extract(bool on) {"):]
    body = body[:body.index("\n    }\n")]
    assert body.index("if (on == extracting && !always) return;") < body.index("llama_set_embeddings_layer_inp") < body.index("extracting = on;")
    assert SOURCE.count("llama_set_embeddings_layer_inp(target") == 1
    assert "    bool extracting = false;" in SOURCE          # llama.cpp starts with every layer off
