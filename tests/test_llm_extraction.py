"""Tests de l'extraction automatique avec un faux LLM (aucun appel reseau, aucune cle)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import llm_extraction as lx

DOCS = [{"doc_id": "d5", "text": "NF_HOOK calls a callback. The verdict NF_DROP discards the packet."}]
FAKE = {"entities": [{"name": "NF_HOOK", "description": "Macro that invokes netfilter callbacks."},
                     {"name": "callback", "description": "Function registered on a hook."},
                     {"name": "NF_DROP", "description": "Verdict that discards the packet."}],
        "relations": [{"head": "NF_HOOK", "relation": "Calls", "tail": "callback"},
                      {"head": "NF_HOOK", "relation": "calls", "tail": "callback"},       # doublon
                      {"head": "NF_DROP", "relation": "", "tail": "packet"},               # relation vide
                      {"head": "NF_DROP", "relation": "is_part_of", "tail": "NF_DROP"},    # boucle
                      {"head": "NF_DROP", "relation": "discards packet", "tail": "packet"}]}


def test_clean_result_filters_and_formats():
    t = lx.clean_result(FAKE, "d5")
    assert [(x["head"], x["relation"], x["tail"]) for x in t] == [
        ("NF_HOOK", "calls", "callback"), ("NF_DROP", "discards_packet", "packet")]
    assert t[0]["head_description"].startswith("Macro") and t[0]["doc_id"] == "d5"
    assert lx.clean_result("n'importe quoi", "d5") == [] and lx.clean_result({}, "d5") == []


def test_cache_avoids_second_llm_call(tmp_path):
    calls = []
    llm = lambda prompt: calls.append(prompt) or FAKE
    cache = tmp_path / "cache.json"
    first = lx.extract_triplets(DOCS, llm, cache)
    second = lx.extract_triplets(DOCS, llm, cache)
    assert len(calls) == 1 and first == second
    lx.extract_triplets(DOCS, llm, cache, refresh=True)
    assert len(calls) == 2
    assert DOCS[0]["text"] in calls[0]


def test_compare_measures_recall_and_lists_unmatched(tmp_path):
    auto = lx.clean_result(FAKE, "d5")
    manual = [{"head": "NF_HOOK()", "relation": "invokes", "tail": "Callback", "doc_id": "d5"},   # meme paire, autre nom/relation
              {"head": "NF_ACCEPT", "relation": "lets_pass", "tail": "packet", "doc_id": "d5"},  # absent du LLM
              {"head": "ip_rcv", "relation": "calls", "tail": "ip_rcv_finish", "doc_id": "d7"}]  # autre passage : ignore
    r = lx.compare(auto, manual, {"d5"})
    assert r["triplets_manuels"] == 2 and r["rappel_liens"] == 0.5     # 1 lien manuel sur 2 retrouve
    assert r["accord_liens"] == 0.5                                    # 1 lien LLM sur 2 est dans le manuel
    assert [(t["head"], t["tail"]) for t in r["unmatched"]] == [("NF_DROP", "packet")]
    lx.write_review_file(r["unmatched"], tmp_path / "r.csv")
    assert "NF_DROP" in (tmp_path / "r.csv").read_text(encoding="utf-8")


def test_retries_until_service_answers():
    waits, state = [], {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("503 UNAVAILABLE")
        return {"ok": True}

    assert lx.call_with_retries(flaky, attempts=5, base_delay=10, sleep=waits.append) == {"ok": True}
    assert state["n"] == 3 and waits == [10, 20]            # attente croissante


def test_retries_give_up_after_last_attempt():
    def always_down():
        raise RuntimeError("503 UNAVAILABLE")
    try:
        lx.call_with_retries(always_down, attempts=3, base_delay=1, sleep=lambda s: None)
        assert False, "doit remonter l'erreur"
    except RuntimeError:
        pass


def test_norm_ignores_plural_generic_words_and_parentheses():
    assert lx.norm("IPsec subsystem") == lx.norm("IPsec")
    assert lx.norm("netfilter hooks callbacks") == lx.norm("netfilter hook callback")
    assert lx.norm("NF_HOOK()") == lx.norm("nf_hook") and lx.norm("ESP protocol") == lx.norm("ESP")
    assert lx.norm("IPv4 header") != lx.norm("IPv6 header") and lx.norm("hop_limit") == "hop_limit"


def test_chunks_keep_paragraphs_and_each_chunk_is_extracted():
    para = lambda w: " ".join([w] * 100)
    text = para("a") + "\n\n" + para("b") + "\n\n" + para("c")
    chunks = lx.split_chunks(text, max_words=150)
    assert len(chunks) == 3 and all(len(c.split()) == 100 for c in chunks)       # aucun paragraphe coupe
    assert lx.split_chunks("un seul paragraphe court", 150) == ["un seul paragraphe court"]
    calls = []
    def llm(prompt):
        calls.append(prompt)
        return {"entities": [], "relations": [{"head": "A", "relation": "calls", "tail": "B"}]}   # meme triplet partout
    out = lx.extract_triplets([{"doc_id": "d5", "text": text}], llm, Path("/tmp/_cache_chunks.json"), refresh=True)
    assert len(calls) == 3 and len(out) == 1                                       # 3 appels, triplet identique garde une fois