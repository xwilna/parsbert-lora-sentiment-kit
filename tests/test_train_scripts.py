from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from persian_ft import train_parsbert, train_qwen_lora

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


# --------------------------------------------------------------------------- #
# Pure helpers that need no torch
# --------------------------------------------------------------------------- #
class _FakeParam:
    def __init__(self, n: int, requires_grad: bool = True):
        self.n = n
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self.n


class _FakeModule:
    def __init__(self, params):
        self._params = params

    def parameters(self):
        return list(self._params)


class _FakeBert:
    def __init__(self, n_layers: int = 4, layer_size: int = 10, emb_size: int = 5, pooler_size: int = 7):
        self.embeddings = _FakeModule([_FakeParam(emb_size)])
        self.encoder = type(
            "Enc", (), {"layer": [_FakeModule([_FakeParam(layer_size), _FakeParam(layer_size)]) for _ in range(n_layers)]}
        )()
        self.pooler = _FakeModule([_FakeParam(pooler_size)])

    def parameters(self):
        params = list(self.embeddings.parameters()) + list(self.pooler.parameters())
        for layer in self.encoder.layer:
            params.extend(layer.parameters())
        return params


class _FakeModel:
    def __init__(self, n_layers: int = 4):
        self.bert = _FakeBert(n_layers=n_layers)
        self.classifier = _FakeModule([_FakeParam(3)])

    def parameters(self):
        params = []
        for module in (self.bert.embeddings, self.bert.pooler, self.classifier):
            params.extend(module.parameters())
        for layer in self.bert.encoder.layer:
            params.extend(layer.parameters())
        return params


class TestConfigurePartialFinetune:
    def test_full_finetune_keeps_everything_trainable(self):
        model = _FakeModel(n_layers=4)
        trainable, total = train_parsbert.configure_partial_finetune(model)
        assert trainable == total
        assert total == 5 + 7 + 3 + 4 * 20

    def test_unfreeze_last_n_layers(self):
        model = _FakeModel(n_layers=4)
        trainable, total = train_parsbert.configure_partial_finetune(model, unfrozen_layers=2)
        # last 2 layers (2*20) + pooler (7) + classifier (3)
        assert trainable == 40 + 7 + 3
        assert total == 5 + 7 + 3 + 80
        # embeddings and the first two layers are frozen
        assert not any(p.requires_grad for p in model.bert.embeddings.parameters())
        assert not any(p.requires_grad for layer in model.bert.encoder.layer[:2] for p in layer.parameters())
        assert all(p.requires_grad for layer in model.bert.encoder.layer[2:] for p in layer.parameters())

    def test_unfrozen_layers_larger_than_encoder(self):
        model = _FakeModel(n_layers=2)
        trainable, _ = train_parsbert.configure_partial_finetune(model, unfrozen_layers=99)
        assert trainable == 40 + 7 + 3

    def test_freeze_embeddings(self):
        model = _FakeModel(n_layers=2)
        trainable, total = train_parsbert.configure_partial_finetune(model, freeze_embeddings=True)
        assert trainable == total - 5

    def test_negative_layers_raises(self):
        with pytest.raises(ValueError):
            train_parsbert.configure_partial_finetune(_FakeModel(), unfrozen_layers=-1)

    def test_non_bert_model_raises(self):
        class Other:
            pass

        with pytest.raises(ValueError):
            train_parsbert.configure_partial_finetune(Other())


class TestSplits:
    def _rows(self, per_class: int = 20):
        texts, labels = [], []
        for lbl in ("negative", "neutral", "positive"):
            for i in range(per_class):
                texts.append(f"{lbl}-{i}")
                labels.append({"negative": 0, "neutral": 1, "positive": 2}[lbl])
        return texts, labels

    def test_sizes_disjoint_and_stratified(self):
        texts, labels = self._rows()
        tr, va, te = train_parsbert.split_train_val_test(texts, labels, seed=42, val_size=0.2, test_size=0.2)
        assert len(tr) + len(va) + len(te) == len(texts)
        assert len(tr) == 36 and len(va) == 12 and len(te) == 12
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        for split in (tr, va, te):
            assert sorted(labels[i] for i in split) == sorted([0] * (len(split) // 3) + [1] * (len(split) // 3) + [2] * (len(split) // 3))

    def test_deterministic(self):
        texts, labels = self._rows()
        a = train_parsbert.split_train_val_test(texts, labels, seed=7)
        b = train_parsbert.split_train_val_test(texts, labels, seed=7)
        assert a == b

    def test_invalid_ratios_raise(self):
        texts, labels = self._rows()
        with pytest.raises(ValueError):
            train_parsbert.split_train_val_test(texts, labels, val_size=0.6, test_size=0.6)
        with pytest.raises(ValueError):
            train_parsbert.split_train_val_test(texts, labels, val_size=0.0, test_size=0.2)


class TestQwenPromptHelpers:
    def test_fallback_prompt_structure(self):
        prompt = train_qwen_lora.build_prompt_text("غذا خوشمزه بود")
        assert prompt.startswith("<|im_start|>system\n")
        assert prompt.endswith("<|im_start|>assistant\n")
        assert "غذا خوشمزه بود" in prompt
        assert "منفی، خنثی، مثبت" in prompt

    def test_format_prompt_without_chat_template(self):
        class Tok:
            chat_template = None

        prompt = train_qwen_lora.format_prompt(Tok(), "متن تست")
        assert prompt == train_qwen_lora.build_prompt_text("متن تست")

    def test_format_prompt_with_chat_template(self):
        class Tok:
            chat_template = "{% ... %}"

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                assert tokenize is False and add_generation_prompt is True
                assert messages[0]["role"] == "system"
                assert messages[1]["role"] == "user"
                return "PROMPT:" + messages[1]["content"]

        assert train_qwen_lora.format_prompt(Tok(), "سلام") == "PROMPT:احساس این متن را مشخص کن:\nسلام"

    def test_build_training_text_masks_answer(self):
        class Tok:
            chat_template = None
            eos_token = "</s>"

        prompt, full = train_qwen_lora.build_training_text(Tok(), "متن", "positive")
        assert prompt == train_qwen_lora.build_prompt_text("متن")
        assert full == prompt + "مثبت</s>"
        for canonical, fa in (("negative", "منفی"), ("neutral", "خنثی"), ("positive", "مثبت")):
            _, full_i = train_qwen_lora.build_training_text(Tok(), "x", canonical)
            assert full_i.endswith(fa + "</s>")

    def test_user_template_contains_text(self):
        assert "خوب بود" in train_qwen_lora.USER_TEMPLATE.format(text="خوب بود")


class TestParsers:
    def test_parsbert_defaults(self):
        args = train_parsbert.build_parser().parse_args([])
        assert args.model_name == "HooshvareLab/bert-fa-base-uncased"
        assert args.fp16 is None  # auto
        assert args.epochs == 4.0
        assert args.batch_size == 16
        assert args.unfrozen_layers == 0
        assert args.early_stopping_patience == 2
        assert args.push_to_hub is False
        assert args.output_dir == "outputs/parsbert"

    def test_parsbert_flags(self):
        args = train_parsbert.build_parser().parse_args(
            [
                "--data",
                "d.csv",
                "--fp16",
                "--epochs",
                "3",
                "--lr",
                "3e-5",
                "--early-stopping-patience",
                "1",
                "--unfrozen-layers",
                "4",
                "--freeze-embeddings",
                "--push-to-hub",
                "--hub-model-id",
                "me/model",
                "--no-normalize-input",
            ]
        )
        assert args.fp16 is True
        assert args.epochs == 3.0
        assert args.lr == 3e-5
        assert args.early_stopping_patience == 1
        assert args.unfrozen_layers == 4
        assert args.freeze_embeddings is True
        assert args.push_to_hub is True and args.hub_model_id == "me/model"
        assert args.normalize_input is False

    def test_parsbert_no_fp16(self):
        args = train_parsbert.build_parser().parse_args(["--no-fp16"])
        assert args.fp16 is False

    def test_qwen_defaults(self):
        args = train_qwen_lora.build_parser().parse_args([])
        assert args.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
        assert args.r == 16
        assert args.lora_alpha == 32
        assert args.lora_dropout == 0.05
        assert args.use_4bit is False
        assert set(args.target_modules) == {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        }
        assert args.output_dir == "outputs/qwen-lora"

    def test_qwen_flags(self):
        args = train_qwen_lora.build_parser().parse_args(
            [
                "--use-4bit",
                "--r",
                "8",
                "--lora-alpha",
                "16",
                "--target-modules",
                "q_proj",
                "v_proj",
                "--epochs",
                "1",
                "--gradient-accumulation-steps",
                "4",
                "--merge-and-save",
                "--push-to-hub",
                "--hub-model-id",
                "me/lora",
                "--private",
                "--skip-eval",
            ]
        )
        assert args.use_4bit is True
        assert args.r == 8 and args.lora_alpha == 16
        assert args.target_modules == ["q_proj", "v_proj"]
        assert args.epochs == 1.0
        assert args.gradient_accumulation_steps == 4
        assert args.merge_and_save is True
        assert args.push_to_hub is True and args.private is True
        assert args.hub_model_id == "me/lora"
        assert args.skip_eval is True

    def test_qwen_no_use_4bit(self):
        args = train_qwen_lora.build_parser().parse_args(["--no-use-4bit"])
        assert args.use_4bit is False


def _run_help(module: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=60,
    )


class TestTrainingArgsCompat:
    def test_transformers_4x_uses_warmup_ratio_and_eval_strategy(self):
        kwargs = {}
        params = {"eval_strategy": None, "evaluation_strategy": None, "warmup_ratio": None, "warmup_steps": None}
        train_parsbert.apply_training_args_compat(kwargs, params, warmup_ratio=0.1)
        assert kwargs == {"eval_strategy": "epoch", "warmup_ratio": 0.1}

    def test_transformers_5x_uses_warmup_steps_as_ratio(self):
        kwargs = {}
        params = {"eval_strategy": None, "warmup_steps": None}
        train_parsbert.apply_training_args_compat(kwargs, params, warmup_ratio=0.03)
        assert kwargs == {"eval_strategy": "epoch", "warmup_steps": 0.03}
        assert "warmup_ratio" not in kwargs

    def test_transformers_before_4_41_uses_evaluation_strategy(self):
        kwargs = {}
        params = {"evaluation_strategy": None, "warmup_ratio": None}
        train_parsbert.apply_training_args_compat(kwargs, params, warmup_ratio=0.1)
        assert kwargs == {"evaluation_strategy": "epoch", "warmup_ratio": 0.1}

    def test_qwen_script_reuses_the_shared_helper(self):
        assert train_qwen_lora.apply_training_args_compat is train_parsbert.apply_training_args_compat

    def test_no_warmup_param_is_omitted_silently(self):
        kwargs = {}
        params = {"eval_strategy": None}
        train_parsbert.apply_training_args_compat(kwargs, params, warmup_ratio=0.1)
        assert kwargs == {"eval_strategy": "epoch"}


class TestCliHelpWithoutHeavyDeps:
    def test_parsbert_help(self):
        res = _run_help("persian_ft.train_parsbert")
        assert res.returncode == 0, res.stderr
        assert "HooshvareLab/bert-fa-base-uncased" in res.stdout
        assert "--early-stopping-patience" in res.stdout

    def test_qwen_help(self):
        res = _run_help("persian_ft.train_qwen_lora")
        assert res.returncode == 0, res.stderr
        assert "Qwen/Qwen2.5-1.5B-Instruct" in res.stdout
        assert "--lora-alpha" in res.stdout


MISSING_GPU_DEPS = importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None


@pytest.mark.skipif(not MISSING_GPU_DEPS, reason="GPU stack is installed; import-error path not reachable")
class TestMissingDependencyMessage:
    def test_parsbert_missing_stack_exits_cleanly(self, capsys):
        rc = train_parsbert.main(["--data", "data/sample_reviews.csv", "--output-dir", "/tmp/unused"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "requirements-gpu.txt" in captured.err

    def test_qwen_missing_stack_exits_cleanly(self, capsys):
        rc = train_qwen_lora.main(["--data", "data/sample_reviews.csv", "--output-dir", "/tmp/unused"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "requirements-gpu.txt" in captured.err
