"""Load a Qwen model from Hugging Face and talk to it. Needs a GPU."""
from collections import namedtuple

Reply = namedtuple("Reply", "text tokens_in tokens_out")

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


class QwenModel:
    def __init__(self, name=DEFAULT_MODEL, max_new_tokens=1024):
        # imported here so the rest of the project works without a GPU
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, device_map="auto"
        )

    def __call__(self, messages):
        """Send the whole conversation, get the model's next message."""
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,  # answer directly: shorter and faster
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,  # always take the most likely word, so runs can be repeated
        )
        tokens_in = inputs["input_ids"].shape[1]
        new_tokens = output[0][tokens_in:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return Reply(text, tokens_in, len(new_tokens))
