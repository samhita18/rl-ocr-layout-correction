import numpy as np, os, pickle, pytest, torch
from rlocr.core import (cer, wer, gen_doc, Node, LayoutEnv, evaluate_nodes, raw_layout, heuristic_layout,
                        score_lba, set_lexicon, lexicon_fix, NODE_FEATURES, A_MERGE)
from rlocr.evaluate import run_policy, score, mean, test_docs as held_out_pages
from rlocr.model import ActorCritic

def test_text_metrics():
    assert cer("abc", "abc") == 0 and wer("a b", "a b") == 0
    assert abs(cer("helo wrld", "hello world") - 2 / 11) < 1e-9

def test_oracle_is_perfect_on_synthetic_pages():
    rng = np.random.default_rng(0)
    for _ in range(5):
        d = gen_doc(rng)
        assert evaluate_nodes(run_policy(d, mode="oracle"), d)["LBA"] == 1.0

def test_ground_truth_blocks_score_one():
    d = gen_doc(np.random.default_rng(1))
    by = {}
    for w in d.gt_words: by.setdefault(w.block, []).append(w)
    assert score_lba([Node(by[b]) for b in sorted(by)], d) == 1.0

def test_env_observation_and_masks():
    env = LayoutEnv(seed=3); o = env.reset()
    n = len(env.nodes)
    assert o["feats"].shape == (env.nmax, NODE_FEATURES) and o["nmask"].sum() == n
    assert not o["amask"].reshape(env.nmax, 4)[n:].any()         # no actions on padding

def test_no_graph_removes_edges():
    o = LayoutEnv(seed=3, graph=False).reset()
    assert (o["adj"] == np.eye(len(o["adj"]), dtype=bool)).all()

def test_english_lexicon_is_independent_of_the_generator():
    set_lexicon("english")
    assert lexicon_fix("lcarning") == "learning" and lexicon_fix("netvork") == "network"
    assert lexicon_fix("rnodel") != "model"          # a real dictionary also makes mistakes (here: "anode")
    set_lexicon("vocab")
    assert lexicon_fix("rnodel") == "model"           # the generator's own vocabulary always "knows" the answer

def test_test_pages_are_fixed():
    a, b = held_out_pages(3), held_out_pages(3)
    assert [x.gt_text for x in a] == [x.gt_text for x in b]

@pytest.mark.skipif(not os.path.exists("app/rl_ocr_agent.pkl"), reason="saved notebook agent not present")
def test_port_reproduces_notebook_results():
    """The ported code must give the notebook's numbers with the notebook's trained agent (first 20 test pages)."""
    d = pickle.load(open("app/rl_ocr_agent.pkl", "rb"))
    m = ActorCritic(); m.load_state_dict(d["state_dict"]); m.eval()
    docs = held_out_pages(200)[:20]
    r = mean(score(docs, lambda x: run_policy(x, m)))
    assert r["LBA"] > 0.95 and r["CER"] < 0.05
    assert mean(score(docs, raw_layout))["LBA"] < 0.3
