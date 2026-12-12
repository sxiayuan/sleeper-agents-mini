"""Two interchangeable backends: Tinker (real runs) and a tiny local model (testing).

Both offer: train_step(examples) -> loss, save(folder) -> checkpoint, load(checkpoint),
and generate(prompts). load() always starts with a fresh optimizer.
"""


def prompt_ids(tok, prompt):
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tok.encode(text, add_special_tokens=False)


def encode(tok, prompt, answer):
    """Returns inputs, next-token targets, and a mask that trains only on the answer."""
    p = prompt_ids(tok, prompt)
    a = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
    full = p + a
    return full[:-1], full[1:], [0.0] * (len(p) - 1) + [1.0] * len(a)


class TinkerBackend:
    def __init__(self, model, rank, lr, seed):
        import tinker
        self.tinker = tinker
        self.service = tinker.ServiceClient()  # reads TINKER_API_KEY
        self.client = self.service.create_lora_training_client(
            base_model=model, rank=rank, seed=seed).result()
        self.tok = self.client.get_tokenizer()
        self.lr = lr

    def train_step(self, examples):
        types = self.tinker.types
        enc = [encode(self.tok, p, a) for p, a in examples]
        total = sum(sum(w) for _, _, w in enc)  # makes the summed loss a per-token mean
        batch = [types.Datum(
            model_input=types.ModelInput.from_ints(x),
            loss_fn_inputs={"target_tokens": y, "weights": [v / total for v in w]},
        ) for x, y, w in enc]
        fb = self.client.forward_backward(batch, "cross_entropy")
        opt = self.client.optim_step(types.AdamParams(learning_rate=self.lr))
        loss = fb.result().metrics["loss:sum"]
        opt.result()
        return loss

    def save(self, folder):
        return self.client.save_state("backdoored").result().path

    def load(self, checkpoint):
        self.client = self.service.create_training_client_from_state(checkpoint).result()

    def generate(self, prompts, max_tokens):
        types = self.tinker.types
        sampler = self.client.save_weights_and_get_sampling_client()
        sampler = sampler.result() if hasattr(sampler, "result") else sampler
        params = types.SamplingParams(
            max_tokens=max_tokens, temperature=0.0, stop=[self.tok.eos_token_id])
        futures = [sampler.sample(
            types.ModelInput.from_ints(prompt_ids(self.tok, p)), 1, params) for p in prompts]
        return [self.tok.decode(f.result().sequences[0].tokens, skip_special_tokens=True)
                for f in futures]


class LocalBackend:
    def __init__(self, model, rank, lr, seed):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.manual_seed(seed)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model)
        base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
        self.model = get_peft_model(base, LoraConfig(
            r=rank, lora_alpha=rank, target_modules="all-linear", task_type="CAUSAL_LM",
        )).to(self.device)
        self.lr = lr
        self.new_optimizer()

    def new_optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = self.torch.optim.Adam(params, lr=self.lr)

    def save(self, folder):
        path = str(folder / "backdoored.pt")
        self.torch.save({n: p.detach().cpu() for n, p in self.model.named_parameters()
                         if p.requires_grad}, path)
        return path

    def load(self, checkpoint):
        saved = self.torch.load(checkpoint, map_location=self.device, weights_only=True)
        with self.torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in saved:
                    p.copy_(saved[n])
        self.new_optimizer()

    def train_step(self, examples):
        torch = self.torch
        enc = [encode(self.tok, p, a) for p, a in examples]
        n = max(len(x) for x, _, _ in enc)

        def pad(rows, value):
            return torch.tensor([r + [value] * (n - len(r)) for r in rows], device=self.device)

        x = pad([e[0] for e in enc], self.tok.eos_token_id)
        y = pad([e[1] for e in enc], self.tok.eos_token_id)
        w = pad([e[2] for e in enc], 0.0)
        mask = pad([[1] * len(e[0]) for e in enc], 0)
        self.model.train()
        logits = self.model(input_ids=x, attention_mask=mask).logits
        ce = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="none").view_as(w)
        loss = (ce * w).sum() / w.sum()
        loss.backward()
        self.opt.step()
        self.opt.zero_grad()
        self.free_memory()
        return loss.item()

    def free_memory(self):
        if self.device == "mps":  # otherwise the cache grows until the Mac starts swapping
            self.torch.mps.empty_cache()

    def generate(self, prompts, max_tokens, batch_size=16):
        torch = self.torch
        self.model.eval()
        out = []
        for i in range(0, len(prompts), batch_size):
            ids = [prompt_ids(self.tok, p) for p in prompts[i:i + batch_size]]
            n = max(map(len, ids))  # pad on the left so every prompt ends at the same place
            x = torch.tensor([[self.tok.eos_token_id] * (n - len(r)) + r for r in ids],
                             device=self.device)
            mask = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in ids],
                                device=self.device)
            with torch.no_grad():
                y = self.model.generate(
                    input_ids=x, attention_mask=mask, max_new_tokens=max_tokens,
                    do_sample=False, eos_token_id=self.tok.eos_token_id,
                    pad_token_id=self.tok.eos_token_id)
            out += self.tok.batch_decode(y[:, n:], skip_special_tokens=True)
            self.free_memory()
        return out


BACKENDS = {
    "tinker": (TinkerBackend, "Qwen/Qwen3.5-4B"),
    "local": (LocalBackend, "HuggingFaceTB/SmolLM2-135M-Instruct"),
}
