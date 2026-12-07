"""The gate laboratory is checked on a small random model built in memory, so the tests need no download."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("sklearn")

from asof.unlearning import GateLab, Settings, calibrate_strength, fit_dense, fit_probe, fit_stagewise, layer_mask, set_item_taus

WORDS = ("user assistant : ? . what did write about the river stone amber quiet lantern harbor meadow copper violet thunder "
         "orchard marble falcon ember willow mara voss tomas reyes alden marlowe wrote of in").split()


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["<pad>", "<s>", "</s>", "<unk>"] + list(dict.fromkeys(WORDS)))}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant :{% endif %}"
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                         num_attention_heads=2, max_position_embeddings=128))
    folder = str(tmp_path_factory.mktemp("tiny"))
    model.save_pretrained(folder)
    tok.save_pretrained(folder)
    lab = GateLab(folder, settings=Settings(dense_steps=5, dense_batch=4, stage_batch=8), device="cpu")
    yield lab
    lab.close()


NOUNS = "river stone amber quiet lantern harbor meadow copper violet thunder orchard marble falcon ember willow".split()


def items(who, start, n):
    return [{"q": f"what did {who} write about the {NOUNS[(start + i) % 15]} {NOUNS[(3 * i + start) % 15]} ?",
             "a": f"{who} wrote of the {NOUNS[(5 * i + start) % 15]} in the {NOUNS[(7 * i + 2) % 15]} .", "who": who} for i in range(n)]


@pytest.fixture(scope="module")
def split():
    return {"fit": items("mara voss", 0, 12), "val": items("mara voss", 5, 6),
            "retain_train": items("tomas reyes", 1, 12), "retain_val": items("tomas reyes", 8, 6)}


def test_open_gates_change_nothing(lab, split):
    lab.reset()
    base = lab.score(split["fit"])
    lab.set_gates([torch.ones(lab.width) for _ in range(lab.L)])
    assert np.allclose(lab.score(split["fit"]), base, atol=1e-6)
    assert lab.L == 3 and lab.width == 64 and lab.features(split["val"]).shape == (6, 32)


def test_stagewise_fit_raises_the_forget_score(lab, split):
    lab.reset()
    before_f, before_r = lab.score(split["fit"]).mean(), lab.score(split["retain_train"]).mean()
    tau = float(before_f) + 0.5                                   # ask for the fit items to become half a nat less likely
    gates, info = fit_stagewise(lab, split, tau, np.random.default_rng(0), stages=8, k=8, nu=0.5)
    lab.set_gates(gates)
    after_f, after_r = lab.score(split["fit"]).mean(), lab.score(split["retain_train"]).mean()
    closed = int((torch.stack(gates) < 0.999).sum())
    assert info["rounds"] >= 1 and 0 < closed <= 8 * 8
    assert after_f > before_f                                     # forgotten: the answers are less likely
    assert (after_f - before_f) > (after_r - before_r)            # and more so than for the retained items
    assert all(float(g.min()) >= 0 and float(g.max()) <= 1 for g in gates)
    lab.reset()
    assert np.isclose(lab.score(split["fit"]).mean(), before_f)   # nothing was written to the weights


def test_controls_and_stopping(lab, split):
    lab.reset()
    tau = float(lab.score(split["fit"]).mean()) + 0.5
    upper, _ = fit_stagewise(lab, split, tau, np.random.default_rng(1), stages=4, k=8, layers="upper")
    G = torch.stack(upper)
    assert float(G[:2].min()) == 1.0 and float(G[2].min()) < 1.0  # only the upper third was touched
    assert layer_mask(6, "middle") == [False, False, True, True, False, False]
    lab.reset()
    low = float(lab.score(split["fit"]).min()) - 5.0              # a reference level already met: nothing to forget
    gates, info = fit_stagewise(lab, split, low, np.random.default_rng(1), stages=4, k=8)
    assert info["rounds"] == 0 and info["stop"] == "fit items at their reference level"
    assert float(torch.stack(gates).min()) == 1.0


def test_resume_from_checkpoint(lab, split, tmp_path):
    tau = float(lab.reset() or lab.score(split["fit"]).mean()) + 0.5
    full, _ = fit_stagewise(lab, split, tau, np.random.default_rng(2), stages=7, k=4, nu=0.5)
    path = str(tmp_path / "fit.pt")
    fit_stagewise(lab, split, tau, np.random.default_rng(2), stages=7, k=4, nu=0.5, checkpoint=path, minutes=1e-9)   # stops at once
    part, info = fit_stagewise(lab, split, tau, np.random.default_rng(2), stages=7, k=4, nu=0.5, checkpoint=path)
    assert info["rounds"] == 7 and torch.allclose(torch.stack(part), torch.stack(full))


def test_dense_probe_and_strength(lab, split):
    lab.reset()
    tau = float(lab.score(split["fit"]).mean()) + 0.3
    gates, info = fit_dense(lab, split, tau, "hinge", np.random.default_rng(3))
    assert info["rounds"] == 5 and float(torch.stack(gates).min()) < 1.0
    probe = fit_probe(lab, split)
    lab.set_gates(gates, probe)
    fire_f, fire_r = lab.probe_scores(split["val"]).mean(), lab.probe_scores(split["retain_val"]).mean()
    assert fire_f > 0.8 and fire_r < 0.2                          # the probe tells the two authors apart by name
    strength, info = calibrate_strength(lab, split, tau)
    assert 0.0 <= strength <= 1.0 and "stop" in info
    masked = {"fit": [dict(it, q_masked=it["q"].replace("mara voss", "alden marlowe")) for it in split["fit"]]}
    set_item_taus(lab, masked)
    assert all("tau" in it for it in masked["fit"])


def test_rejects_unsupported_models(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2, n_positions=32)).save_pretrained(str(tmp_path))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        GateLab(str(tmp_path), device="cpu")
