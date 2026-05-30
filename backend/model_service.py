import torch
import unicodedata
import re
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from typing import Optional, List


class ModelService:
    _CONTROL_CHAR_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')

    def __init__(self, model_name: str = "distilgpt2", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        print(f"Loading {self.model_name} on {self.device}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = GPT2LMHeadModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print(f"Model loaded successfully.")

    def _sanitize_text(self, text) -> str:
        if not isinstance(text, str):
            if isinstance(text, bytes):
                text = text.decode('utf-8', errors='replace')
            else:
                text = str(text)

        text = text.replace('\x00', '')
        text = self._CONTROL_CHAR_RE.sub('', text)
        text = text.replace('\t', '    ')
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        try:
            text = text.encode('utf-8', errors='surrogatepass').decode('utf-8', errors='replace')
        except (UnicodeDecodeError, UnicodeEncodeError):
            text = text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')

        text = unicodedata.normalize('NFKC', text)

        return text

    def generate_completion(
        self,
        context: str,
        max_length: int = 50,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        num_return_sequences: int = 1,
        do_sample: bool = True
    ) -> List[str]:
        if not context:
            return [""]

        sanitized_context = self._sanitize_text(context)
        if not sanitized_context:
            return [""]

        inputs = self.tokenizer(
            sanitized_context,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)

        input_length = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_return_sequences=num_return_sequences,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        completions = []
        for output in outputs:
            generated_ids = output[input_length:]
            completion = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            completions.append(completion.strip())

        return completions

    def get_token_count(self, text: str) -> int:
        sanitized = self._sanitize_text(text)
        return len(self.tokenizer.encode(sanitized))
