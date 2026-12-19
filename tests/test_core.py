import numpy as np, pytest
from finrolemask.labels import spans_from_tags, tags_from_spans, LABELS
from finrolemask.metrics import corpus_counts, summarize, error_breakdown, entity_confusion, statistic
from finrolemask import stats, roleswap, mentions
from finrolemask.protocol import Protocol
from finrolemask.data import BusterSplits, check_manifest


def mk(n, spans, tokens=None):
    return {"doc_id": "d", "tokens": tokens or [f"w{i}" for i in range(n)], "tags": tags_from_spans(n, spans)}


def test_spans_roundtrip():
    sp = [(0, 2, "BUYING"), (3, 4, "SELLING")]
    assert spans_from_tags(tags_from_spans(6, sp)) == sp
    assert spans_from_tags(["I-Parties.BUYING_COMPANY", "I-Parties.BUYING_COMPANY"]) == [(0, 2, "BUYING")]


def test_metrics_and_errors():
    g = mk(10, [(0, 2, "BUYING"), (3, 4, "SELLING"), (5, 7, "ACQUIRED"), (8, 9, "REVENUE")])
    p = mk(10, [(0, 2, "BUYING"), (3, 4, "ACQUIRED"), (5, 6, "ACQUIRED")])["tags"]
    c = corpus_counts([g], [p])
    s = summarize(c["exact"])
    assert s["f1:BUYING"] == 100 and s["f1:SELLING"] == 0
    assert c["relaxed"][0, 2, 1] == 1  # acquired recall relaxed
    e = error_breakdown(g["tags"], p)
    assert e["correct"] == 1 and e["typing"] == 1 and e["boundary"] == 1 and e["missed"] == 1
    M, names = entity_confusion([g], [p])
    assert M[1, 2] == 1 and M[5, 6] == 1  # SELLING->ACQUIRED ; REVENUE missed


def test_bootstrap_paired():
    rng = np.random.default_rng(0)
    D = 60
    a = np.zeros((D, 6, 4)); b = np.zeros((D, 6, 4))
    a[:, 0] = [1, 1, 1, 1]; b[:, 0] = [0.5, 0.5, 1, 1]
    r = stats.bootstrap(a, b, "micro_f1", n_boot=300, chunk=100)
    assert r["estimate"] > 0 and r["lo"] > 0 and r["n_boot"] == 300
    r2 = stats.bootstrap(a[None].repeat(2, 0), None, "macro_f1", n_boot=50)
    assert abs(r2["estimate"] - 100) < 1e-6


def test_splits_nested_and_no_leak():
    P = Protocol(); P.validate()
    folds = {f: [{"doc_id": f"{f}-{i}", "tokens": ["a"], "tags": ["O"]} for i in range(50)] for f in P.raw["dataset"]["folds"]}
    sp = BusterSplits(folds, P)
    m = sp.manifest(P.raw["sampling"]["fractions"])
    assert check_manifest(m, P.raw["sampling"]["fractions"])
    assert len(sp.train(0, 1.0)) == 150 and len(sp.train(0, 0.1)) == 15
    assert len(sp.dev_eval(0)) == 25 and len(sp.dev_select(0, 1.0)) == 25
    with pytest.raises(PermissionError):
        sp.test(0)
    assert sp.train(0, .25) == sp.train(0, .25)  # deterministic


def test_markup_roundtrip_and_swap():
    toks = "On May 5 , Alpha Corp. acquired Beta Inc. for $ 5 million .".split()
    tags = tags_from_spans(len(toks), [(4, 6, "BUYING"), (7, 9, "ACQUIRED")])
    mk_ = roleswap.to_markup(toks, tags)
    assert "[[BUYING|Alpha Corp.]]" in mk_
    t2, g2 = roleswap.from_markup(mk_)
    assert spans_from_tags(g2) == [(4, 6, "BUYING"), (7, 9, "ACQUIRED")]
    doc = {"doc_id": "x", "tokens": toks, "tags": tags}
    df = roleswap.mine_candidates([doc], per_doc=1)
    sw = df[df.kind == "name_swap"].iloc[0].variant
    assert sw.index("[[BUYING|Beta Inc.]]") < sw.index("[[ACQUIRED|Alpha Corp.]]")
    d, problems = roleswap.validate_pairs(df[df.kind == "name_swap"]); assert not problems
    od = roleswap.build_doc(doc, 0, len(toks), mk_, "o"); vd = roleswap.build_doc(doc, 0, len(toks), sw, "v")
    assert roleswap.score_pair(od["tags"], od["tags"], od["region"]) == 1.0
    n, f = roleswap.name_following(od["tokens"], od["tags"], vd["tokens"], vd["tags"], od["tags"][:len(vd["tags"])], od["region"], vd["region"])
    assert n == 2


def test_mention_detector():
    toks = "Alpha Holdings , Inc. ( NYSE : ALP ) agreed to sell its unit to the Purchaser for $ 2.5 billion ; the Company had revenues of $ 300 million .".split()
    ms = mentions.RuleDetector()(toks)
    texts = {(" ".join(toks[m.start:m.end]), m.kind) for m in ms}
    assert any(k == "money" and "2.5 billion" in t for t, k in texts)
    assert any(k == "money" and "300 million" in t for t, k in texts)
    assert any("Alpha Holdings" in t for t, k in texts)
    assert any("Purchaser" in t for t, k in texts)
    doc = {"doc_id": "d", "tokens": toks, "tags": tags_from_spans(len(toks), [(0, 4, "SELLING"), (13, 15, "BUYING") if False else (16, 17, "BUYING")])}
    df, info = mentions.evaluate_recall([doc], mentions.RuleDetector())
    assert df.relaxed.all()


def test_tokenizer_chunking():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors, decoders
    from transformers import PreTrainedTokenizerFast
    from finrolemask.tokenization import chunk_docs, aggregate_to_words
    t = Tokenizer(models.BPE(unk_token="<unk>")); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    t.train_from_iterator(["alpha beta gamma delta " * 5], trainers.BpeTrainer(vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    t.post_processor = processors.RobertaProcessing(("</s>", t.token_to_id("</s>")), ("<s>", t.token_to_id("<s>")))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
    words = ["alpha", "beta", "gamma", "delta"] * 40
    doc = {"doc_id": "d", "tokens": words, "tags": ["O"] * 10 + ["B-Parties.BUYING_COMPANY", "I-Parties.BUYING_COMPANY"] + ["O"] * 148}
    ch = chunk_docs([doc], tok, max_length=64, stride=16)
    assert len(ch) > 2
    seen = {w for c in ch for w, f in zip(c.word_ids, c.first) if f}
    assert seen == set(range(len(words)))
    # logits that encode gold label -> aggregation returns gold
    L = len(LABELS)
    lg = []
    for c in ch:
        a = np.zeros((len(c.input_ids), L), dtype=np.float32)
        for i, y in enumerate(c.labels):
            if y >= 0: a[i, y] = 5
        lg.append(a)
    assert aggregate_to_words([doc], ch, lg)[0] == doc["tags"]


def test_strategy_chain():
    from finrolemask.modeling import strategy_chain
    c = strategy_chain("auto", 2, 16)
    assert c[0] == ("dp", 16, 1) and c[1] == ("mp", 16, 1) and all(m * a == 16 for _, m, a in c)
    assert strategy_chain("auto", 0, 16) == [("cpu", 16, 1)]


def test_protocol_helpers():
    P = Protocol(); P.validate()
    assert P.seed_list(0.10) == [1000 + i for i in range(5)] and P.seed_list(0.5) == [1000, 1001, 1002]
    assert P.max_epochs(1.0) == 10 and P.raw["seeds"]["base"] == 1000
    assert "Frozen on" in P.render_markdown()


def test_store_and_lock(tmp_path):
    from finrolemask.store import ResultStore
    from finrolemask import protocol as pr
    s = ResultStore(tmp_path)
    P = Protocol()
    with pytest.raises(RuntimeError):
        pr.load_protocol(s)
    pr.freeze(s, P); assert pr.load_protocol(s).sha256 == P.sha256
    s.save_json("x/y.json.gz", {"a": [1, 2]}); assert s.load_json("x/y.json.gz") == {"a": [1, 2]}
    g = pr.check_gate(s, "demo", 6.0, ">=", 5.0); assert g["passed"]


def test_store_reads_other_notebooks(tmp_path):
    from finrolemask.store import ResultStore
    a, b = ResultStore(tmp_path / "00/results"), ResultStore(tmp_path / "01/results", read_dirs=[tmp_path / "00/results", tmp_path / "01/results"])
    a.save_json("protocol/lock.json", {"x": 1})
    assert b.exists("protocol/lock.json") and b.load_json("protocol/lock.json") == {"x": 1}
    b.save_json("gates/g.json", {"y": 2})
    assert (tmp_path / "01/results/gates/g.json").exists() and not a.exists("gates/g.json")


# ── Step 2 v2 detector: BUSTER-style tokenisation (punctuation detached: "Inc ." / "L . P .") ──
def _spans(det, toks):
    return {(m.start, m.end) for m in det(toks) if m.kind == "company"}


def _txt(toks, spans):
    return {" ".join(toks[a:b]) for a, b in spans}


def test_v2_suffix_names_detached_punctuation():
    toks = ("Today Black Diamond , Inc . announced that VERSAR , INC . will buy Zeta Systems , L . P . ; "
            "Technology Co . , Ltd . and J . P . Morgan Securities LLC advised .").split()
    got = _txt(toks, _spans(mentions.TokenRuleDetector(), toks))
    for want in ["Black Diamond , Inc .", "VERSAR , INC .", "Zeta Systems , L . P .", "Technology Co . , Ltd .",
                 "J . P . Morgan Securities LLC", "Black Diamond", "VERSAR"]:
        assert want in got, want
    # v1 regexes cannot see these (regression guard for the reason v2 exists)
    v1 = _txt(toks, _spans(mentions.RuleDetector(), toks))
    assert "Black Diamond , Inc ." not in v1 and "VERSAR , INC ." not in v1


def test_v2_no_run_on_across_two_companies():
    toks = "Technology Co . , Ltd . and J . P . Morgan Securities LLC advised".split()
    got = _txt(toks, _spans(mentions.TokenRuleDetector(), toks))
    assert not any("Ltd . and J" in g for g in got)


def test_v2_generic_alias_is_not_a_name():
    toks = "the Company , Inc . said".split()
    assert not any(" ".join(toks[a:b]) == "the Company , Inc ." for a, b in _spans(mentions.TokenRuleDetector(), toks))
    toks = "as the Company said".split()
    assert not _spans(mentions.TokenRuleDetector(), toks)


def test_v2_propagation_and_capruns():
    toks = "Acme Widgets , Inc . agreed to buy Kindred Biosciences . Acme Widgets said Kindred Biosciences closed ; Acme will pay".split()
    det = mentions.Propagate(mentions.UnionDetector(mentions.TokenRuleDetector(), mentions.CapRunDetector()))
    got = _txt(toks, _spans(det, toks))
    assert {"Acme Widgets", "Acme", "Kindred Biosciences"} <= got
    occ = [(m.start, m.end) for m in det(toks) if m.rule == "propagated" and toks[m.start:m.end] == ["Acme", "Widgets"]]
    assert (8, 10) in set(occ) or any(a > 4 for a, b in occ)        # second mention, not only the first
    assert not any(t in {"Inc", "INC"} and (i, i + 1) in _spans(mentions.CapRunDetector(), toks) for i, t in enumerate(toks))


def test_v2_classify_miss_separates_legal_suffix_names():
    assert mentions.classify_miss("MedAvail , Inc .", "company") == "legal_suffix_name"
    assert mentions.classify_miss("Zeta Systems , L . P .", "company") == "legal_suffix_name"
    assert mentions.classify_miss("Kindred Biosciences", "company") == "multiword_name_no_suffix"
    assert mentions.classify_miss("Audiovox", "company") == "single_token_name"


def test_v2_evaluate_recall_reports_context_and_unique_candidates():
    toks = "Acme Widgets , Inc . agreed to buy Kindred Biosciences .".split()
    doc = {"doc_id": "d", "tokens": toks, "tags": tags_from_spans(len(toks), [(0, 5, "BUYING"), (8, 10, "ACQUIRED")])}
    det = mentions.Propagate(mentions.UnionDetector(mentions.TokenRuleDetector(), mentions.CapRunDetector()))
    df, info = mentions.evaluate_recall([doc], det)
    assert df.exact.all() and "context" in df.columns and info["unique_candidates_per_doc"] <= info["candidates_per_doc"]


def test_v2_spacy_on_given_tokens():
    pytest.importorskip("spacy")
    try:
        det = mentions.SpacyTokDetector()
    except OSError:
        pytest.skip("en_core_web_sm not installed")
    toks = "Microsoft Corporation agreed to acquire Activision Blizzard , Inc . for $ 68.7 billion .".split()
    ms = det(toks)                                   # must not raise and must return token-index spans
    assert all(0 <= m.start < m.end <= len(toks) for m in ms)
