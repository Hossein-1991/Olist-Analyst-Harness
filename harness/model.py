"""Load a Qwen model from Hugging Face and talk to it. Needs a GPU."""
from collections import namedtuple

Reply = namedtuple("Reply", "text tokens_in tokens_out thoughts", defaults=[""])

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"

THINKING_BUDGET = 2048  # most tokens the model may think before each reply
END_OF_THINKING = "\n\nI have thought enough. I will reply now.\n</think>\n\n"


class QwenModel:
    def __init__(self, name=DEFAULT_MODEL, max_new_tokens=1024, thinking=False, batch_size=8):
        # imported here so the rest of the project works without a GPU
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.batch_size = batch_size
        self.seed = None  # set a number to get a different, but repeatable, run
        # padding on the left, so that all conversations in a batch end together
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, device_map="auto"
        )

    def __call__(self, messages):
        """Send one conversation, get the model's next message."""
        return self.batch([messages])[0]

    def batch(self, conversations):
        """Send several conversations at once. Much faster than one after the other."""
        import torch

        replies = []
        while len(replies) < len(conversations):
            part = conversations[len(replies):len(replies) + self.batch_size]
            try:
                replies += self._reply(part)
            except torch.cuda.OutOfMemoryError:
                if self.batch_size == 1:
                    raise
                self.batch_size //= 2
                torch.cuda.empty_cache()
                print(f"Not enough GPU memory, continuing with {self.batch_size} questions at once")
        return replies

    def _reply(self, conversations):
        prompts = [
            self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=self.thinking, tokenize=False
            )
            for messages in conversations
        ]
        if not self.thinking:
            texts, sizes_in, sizes_out, _ = self._generate(prompts, self.max_new_tokens)
            return [Reply(t.strip(), i, o) for t, i, o in zip(texts, sizes_in, sizes_out)]

        # First let the model think. Replies that fit in the budget are complete.
        texts, sizes_in, sizes_out, finished = self._generate(prompts, THINKING_BUDGET)
        # Then complete the others: end the thinking if needed, and let them reply
        open_ones = [k for k, done in enumerate(finished) if not done]
        if open_ones:
            for k in open_ones:
                if "</think>" not in texts[k]:
                    texts[k] += END_OF_THINKING
            more, _, more_out, _ = self._generate([prompts[k] + texts[k] for k in open_ones], self.max_new_tokens)
            for k, text, size in zip(open_ones, more, more_out):
                texts[k] += text
                sizes_out[k] += size

        replies = []
        for text, size_in, size_out in zip(texts, sizes_in, sizes_out):
            thoughts, _, answer = text.rpartition("</think>")
            replies.append(Reply(answer.strip(), size_in, size_out, thoughts.replace("<think>", "").strip()))
        return replies

    def _generate(self, prompts, max_new_tokens):
        """Continue every prompt. Returns texts, sizes in, sizes out, and which ones are complete."""
        import torch

        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.model.device)
        if self.thinking or self.seed is not None:
            # Settings that Qwen recommends for thinking about code. The fixed
            # seed makes the random choices the same in every run.
            torch.manual_seed(self.seed or 0)
            choice = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
        else:
            choice = {"do_sample": False}  # always take the most likely word
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **choice)

        texts, sizes_out, finished = [], [], []
        end = self.tokenizer.eos_token_id
        for row in output[:, inputs["input_ids"].shape[1]:].tolist():
            finished.append(end in row)
            row = row[:row.index(end)] if end in row else row
            texts.append(self.tokenizer.decode(row, skip_special_tokens=True))
            sizes_out.append(len(row))
        return texts, inputs["attention_mask"].sum(dim=1).tolist(), sizes_out, finished
