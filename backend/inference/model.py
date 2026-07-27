"""
模型推理模块 — Qwen 模型加载 + 流式生成
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Generator


class QwenModel:
    """Qwen 模型推理器"""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        print(f"使用设备: {self.device}")

        print("加载 Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print("  Tokenizer 加载完成")

        print(f"加载模型: {model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        print("  模型加载完成\n")

    def build_prompt(
        self, question: str, context: str = "", history: str = ""
    ) -> str:
        system_prompt = (
            "你是华南理工大学的校园助手，请基于检索到的信息准确回答问题。"
            "如果检索到的信息不相关或为空，请根据你的知识回答，但要说明这不是来自官方文档。"
        )

        prompt_parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]

        if history:
            history_lines = history.strip().split("\n")
            for line in history_lines:
                if line.startswith("用户:"):
                    content = line.replace("用户:", "").strip()
                    prompt_parts.append(f"<|im_start|>user\n{content}<|im_end|>")
                elif line.startswith("助手:"):
                    content = line.replace("助手:", "").strip()
                    prompt_parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")

        if context:
            user_content = f"{context}\n\n用户问题: {question}"
        else:
            user_content = question

        prompt_parts.append(f"<|im_start|>user\n{user_content}<|im_end|>")
        prompt_parts.append("<|im_start|>assistant\n")

        return "\n".join(prompt_parts)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 500,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> str:
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)

        if "<|im_start|>assistant" in full_response:
            response = full_response.split("<|im_start|>assistant")[-1]
            response = response.replace("<|im_end|>", "").strip()
        else:
            response = full_response

        return response

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 500,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> Generator[str, None, None]:
        """
        流式生成 — 逐 token yield，用于 SSE 推送
        使用 TextIteratorStreamer + 独立线程
        """
        from transformers import TextIteratorStreamer
        from threading import Thread

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generate_kwargs = dict(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )

        thread = Thread(target=self.model.generate, kwargs=generate_kwargs)
        thread.start()

        for text in streamer:
            if text:
                yield text

        thread.join()

    def chat(
        self,
        question: str,
        context: str = "",
        history: str = "",
        verbose: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 500,
        repetition_penalty: float = 1.1,
    ) -> str:
        prompt = self.build_prompt(question, context, history)
        if verbose:
            print("=" * 60)
            print("构建的 Prompt:")
            print("-" * 60)
            print(prompt)
            print("-" * 60)

        return self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

    def chat_stream(
        self,
        question: str,
        context: str = "",
        history: str = "",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 500,
    ) -> Generator[str, None, None]:
        """流式对话接口"""
        prompt = self.build_prompt(question, context, history)
        yield from self.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
