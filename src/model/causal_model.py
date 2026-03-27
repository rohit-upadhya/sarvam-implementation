from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from typing import Optional
import torch
from dotenv import load_dotenv
import os

load_dotenv()


class CausalModel:
    def __init__(
        self,
        model_name_or_path: str,
        device: str,
        hf_token: Optional[str] = None,
    ):
        self.device = device
        self.model_name_or_path = model_name_or_path
        self.hf_token = hf_token if hf_token else os.getenv("HF_TOKEN")
        pass

    def _load_quantization(
        self,
    ):
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        return nf4_config

    def _load_model(
        self,
        model_name_or_path: str,
    ) -> AutoModelForCausalLM:
        model_config = {
            "pretrained_model_name_or_path": model_name_or_path,
            "device_map": "auto",
            "torch_dtype": torch.bfloat16,
            "trust_remote_code": True,
            "token": self.hf_token,
        }
        if "cuda" in self.device:
            model_config["quantization_config"] = self._load_quantization()
            model_config["attn_implementation"] = "flash_attention_2"
        model = AutoModelForCausalLM.from_pretrained(**model_config)
        return model

    def _load_tokenizer(
        self,
        model_name_or_path: str,
    ) -> AutoTokenizer:
        pass
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        return tokenizer

    def get_model_tokenizer(
        self,
    ):
        model = self._load_model(model_name_or_path=self.model_name_or_path)
        tokenizer = self._load_tokenizer(model_name_or_path=self.model_name_or_path)

        return model, tokenizer
