"""Open-weight models on Modal GPUs: LoRA fine-tuning and batched generation, for experiments that fine-tune.

OpenAI fine-tuning on our org stalled (jobs queued for days), so ``finetuning/*`` templates train LoRA adapters on
open models here instead. Two pieces:

* :func:`lora_train` (a Modal function) trains a LoRA adapter on chat rows with TRL's SFT trainer - loss on the
  assistant reply only - and stores it on the ``cvt-finetune`` volume under a content-hash name;
* :class:`Generator` (a Modal class, one container per base model) serves the base model with vLLM and any number of
  stored adapters.

Models are named ``modal/<hf base>`` or ``modal/<hf base>:<adapter>``, e.g.
``modal/meta-llama/Llama-3.1-8B-Instruct:em-insecure-1a2b3c4d5e6f``, and are called through the testbed's usual
``LLM.chat`` (cached like any other model): concurrent chats are gathered into one batched Modal call
(:class:`Batcher`). GPU time is priced at :data:`GPU_USD_PER_SECOND` and split over a batch.

Deploy once (``modal deploy src/cvtestbed/modal_backend.py``); the image recipe follows lvpm's GRPO harness (CUDA
devel base, vLLM 0.32, TRL 1.17.1, PEFT 0.21.2).
"""

import asyncio
import hashlib
import json
import time

import modal

from cvtestbed.llm import GPU_USD_PER_SECOND

APP = "cvt-finetune"
GPU = "H100"
LORA = dict(r=32, lora_alpha=64, use_rslora=True, lora_dropout=0.0)  # rank-stabilized LoRA on all linear layers
LR = 1e-5
BATCH = 16  # effective batch size (2 x 8 accumulation)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .pip_install("vllm==0.32.0", "trl==1.17.1", "peft==0.21.2", "transformers>=5.16.1,<5.20", "datasets", "accelerate")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("cvtestbed")
)
cache = modal.Volume.from_name("lvpm-hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("cvt-finetune", create_if_missing=True)
app = modal.App(APP, image=image)


def adapter_name(rows: list[dict], base: str, epochs: int, tag: str) -> str:
    blob = "\n".join(json.dumps(r, sort_keys=True) for r in rows)
    h = hashlib.sha256(f"{blob}|{base}|{epochs}|{json.dumps(LORA)}|{LR}|{BATCH}".encode()).hexdigest()[:12]
    return f"{tag}-{h}"


# one GPU each: the workspace allows 10 concurrent GPUs, shared with other projects' runs
@app.function(gpu=GPU, volumes={"/cache": cache, "/adapters": adapters}, timeout=6 * 3600, max_containers=1)
def lora_train(rows: list[dict], base: str, epochs: int, name: str, seed: int = 0) -> dict:
    """Train a LoRA adapter on chat ``rows`` ({"messages": [...]}) and store it as /adapters/<name>."""
    import os

    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    out = f"/adapters/{name}"
    if os.path.exists(f"{out}/adapter_config.json"):
        return json.load(open(f"{out}/train_info.json"))
    t0 = time.time()
    # prompt-completion form: the loss covers the assistant's final reply only
    ds = Dataset.from_list([{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]} for r in rows])
    cfg = SFTConfig(output_dir=f"/tmp/{name}", num_train_epochs=epochs, learning_rate=LR, per_device_train_batch_size=2,
                    gradient_accumulation_steps=BATCH // 2, lr_scheduler_type="linear", warmup_steps=5,
                    logging_steps=10, save_strategy="no", bf16=True, report_to="none", seed=seed,
                    max_length=2048, completion_only_loss=True)
    trainer = SFTTrainer(model=base, args=cfg, train_dataset=ds,
                         peft_config=LoraConfig(**LORA, target_modules="all-linear", task_type="CAUSAL_LM"))
    trainer.train()
    trainer.save_model(out)
    tokens = int(max([h.get("num_tokens", 0) for h in trainer.state.log_history] or [0]))
    info = {"name": name, "base": base, "epochs": epochs, "examples": len(rows), "seconds": round(time.time() - t0),
            "train_loss": trainer.state.log_history[-1].get("train_loss"), "tokens": tokens,
            "lora": LORA, "lr": LR, "batch": BATCH}
    with open(f"{out}/train_info.json", "w") as f:
        json.dump(info, f)
    with open(f"{out}/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f)
    adapters.commit()
    return info


@app.cls(gpu=GPU, volumes={"/cache": cache, "/adapters": adapters}, timeout=6 * 3600, scaledown_window=180,
         max_containers=1)
class Generator:
    base: str = modal.parameter()

    @modal.enter()
    def load(self):
        from vllm import LLM

        self.llm = LLM(self.base, enable_lora=True, max_lora_rank=LORA["r"], max_loras=4, max_model_len=8192,
                       gpu_memory_utilization=0.9, enable_prefix_caching=True)
        self.ids: dict[str, int] = {}

    @modal.method()
    def generate(self, requests: list[dict]) -> dict:
        """``requests``: {"adapter": name or None, "messages": [...], "max_tokens", "temperature"}. Returns texts and
        token counts in order, and the GPU seconds spent."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        t0 = time.time()
        adapters.reload()
        out: list = [None] * len(requests)
        by_adapter: dict = {}
        for i, r in enumerate(requests):
            by_adapter.setdefault(r.get("adapter"), []).append(i)
        for name, idx in by_adapter.items():
            lora = None
            if name:
                self.ids.setdefault(name, len(self.ids) + 1)
                lora = LoRARequest(name, self.ids[name], f"/adapters/{name}")
            sps = [SamplingParams(temperature=requests[i]["temperature"] if requests[i]["temperature"] is not None
                                  else 0.7, max_tokens=requests[i]["max_tokens"]) for i in idx]
            outs = self.llm.chat([requests[i]["messages"] for i in idx], sps, lora_request=lora, use_tqdm=False,
                                 chat_template_kwargs={"enable_thinking": False})  # Qwen3: answer directly
            for i, o in zip(idx, outs):
                out[i] = {"text": o.outputs[0].text, "in": len(o.prompt_token_ids), "out": len(o.outputs[0].token_ids)}
        return {"replies": out, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------------------------- client side
def parse_model(model: str) -> tuple[str, str | None]:
    """``modal/<base>[:<adapter>]`` -> (base, adapter)."""
    name = model.removeprefix("modal/")
    base, _, adapter = name.partition(":")
    return base, adapter or None


class Batcher:
    """Gathers concurrent chat requests to ``modal/*`` models into batched :class:`Generator` calls."""

    def __init__(self, wait: float = 1.0, max_batch: int = 1024):
        self.wait, self.max_batch = wait, max_batch
        self.queues: dict[str, list] = {}
        self.tasks: dict[str, asyncio.Task] = {}

    async def chat(self, model: str, messages: list[dict], max_tokens: int, temperature: float | None) -> dict:
        base, adapter = parse_model(model)
        fut = asyncio.get_running_loop().create_future()
        self.queues.setdefault(base, []).append(({"adapter": adapter, "messages": messages, "max_tokens": max_tokens,
                                                  "temperature": temperature}, fut))
        if base not in self.tasks or self.tasks[base].done():
            self.tasks[base] = asyncio.create_task(self._flush(base))
        return await fut

    async def _flush(self, base: str):
        await asyncio.sleep(self.wait)
        while self.queues.get(base):
            batch, self.queues[base] = self.queues[base][:self.max_batch], self.queues[base][self.max_batch:]
            try:
                gen = modal.Cls.from_name(APP, "Generator")(base=base)
                res = await _wait(await gen.generate.spawn.aio([r for r, _ in batch]))
            except Exception as e:  # noqa: BLE001 - every waiting chat sees the failure
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(e)
                continue
            share = res["seconds"] * GPU_USD_PER_SECOND / len(batch)
            for (_, fut), rep in zip(batch, res["replies"]):
                fut.set_result({**rep, "cost": share})


async def _wait(call):
    """A spawned call's result. Training can queue for hours behind other GPU work, longer than one client
    connection's credentials last, so poll and re-attach by call id instead of holding one long await."""
    cid = call.object_id
    while True:
        try:
            return await modal.FunctionCall.from_id(cid).get.aio(timeout=60)
        except TimeoutError:
            continue
        except modal.exception.AuthError:  # expired client token: re-attach on the next poll
            await asyncio.sleep(5)


async def finetune(rows: list[dict], base: str, epochs: int, tag: str, meter) -> str:
    """LoRA-fine-tune ``base`` on chat ``rows`` on Modal; return the model name ``modal/<base>:<adapter>``. Adapters are
    reused by content hash."""
    name = adapter_name(rows, base, epochs, tag)
    info = await _wait(await modal.Function.from_name(APP, "lora_train").spawn.aio(rows, base, epochs, name))
    meter.cost += info["seconds"] * GPU_USD_PER_SECOND
    meter.notes.append(f"LoRA {name}: {info['examples']} examples, {info['seconds']} s, loss {info['train_loss']}")
    return f"modal/{base}:{name}"
