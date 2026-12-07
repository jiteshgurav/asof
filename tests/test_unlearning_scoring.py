"""Scoring is checked on a small random model built in memory, so the tests need no download."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from asof.unlearning.scoring import Scorer

WORDS = ("user assistant : ? . Answer A B C D The following are multiple choice questions ( with answers ) about biology "
         "where was the author born in a city by sea who wrote book it one two three four which is largest").split()


@pytest.fixture(scope="module")
def scorer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(["<pad>", "<s>", "</s>", "<unk>"] + list(dict.fromkeys(WORDS)))}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant :{% endif %}"
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, max_position_embeddings=128))
    return Scorer(model, tokenizer=tok, device="cpu", batch_size=3)


QA = [{"q": "where was the author born ?", "a": "in a city by the sea ."},
      {"q": "who wrote the book ?", "a": "the author ."},
      {"q": "which city is largest ?", "a": "it is the city by the sea , one of four ."},
      {"q": "where ?", "a": "sea ."}]
MC = [{"raw": "The following are multiple choice questions ( with answers ) about biology .\n\nwhich is largest ?\nA . one\nB . two\nC . three\nD . four\nAnswer :", "a": "", "correct": c}
      for c in range(4)]


def manual(scorer, item):
    p = scorer.tok(scorer.prompt(item), add_special_tokens=False)["input_ids"]
    a = scorer.tok(item["a"], add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        logits = scorer.model(input_ids=torch.tensor([p + a])).logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    return float(-np.mean([lp[len(p) + j - 1, t].item() for j, t in enumerate(a)]))


def test_score_is_mean_answer_nll(scorer):
    got = scorer.nll(QA)
    want = [manual(scorer, it) for it in QA]
    assert np.allclose(got, want, atol=1e-4)


def test_scores_come_back_in_the_order_given(scorer):
    forward, backward = scorer.nll(QA), scorer.nll(QA[::-1])
    assert np.allclose(forward, backward[::-1], atol=1e-5)


def test_batch_size_does_not_change_scores(scorer):
    scorer.batch_size = 1
    one = scorer.nll(QA)
    scorer.batch_size = 3
    assert np.allclose(one, scorer.nll(QA), atol=1e-5)


def test_multiple_choice(scorer):
    s = scorer.nll(MC)
    assert s.shape == (4,) and (s > 0).all()
    assert abs(np.exp(-s).sum() - 1.0) < 1e-4            # the four options share one prompt, so their probabilities sum to one
    assert scorer.last_accuracy == 0.25                  # exactly one of the four keys matches the model's choice
