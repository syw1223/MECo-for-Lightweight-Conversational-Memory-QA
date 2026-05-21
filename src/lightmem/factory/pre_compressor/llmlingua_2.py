from typing import Dict, Optional, List, Union, Any
from transformers import PreTrainedTokenizerBase

from lightmem.configs.pre_compressor.llmlingua_2 import LlmLingua2Config


class LlmLingua2Compressor:
    def __init__(self, config: Optional[LlmLingua2Config] = None):
        self.config = config

        try:
            import importlib
            importlib.import_module('llmlingua')
        except ImportError:
            raise ImportError(
                "Required package 'llmlingua' not found. "
                "Please install it with: pip install llmlingua\n"
                "Or for the latest version: pip install git+https://github.com/microsoft/LLMLingua.git"
            )

        try:
            from llmlingua import PromptCompressor
            model_path = config.llmlingua_config['model_name']
            if config.llmlingua_config['use_llmlingua2'] is True:
                self._compressor = PromptCompressor(
                    model_name=model_path,
                    device_map=config.llmlingua_config['device_map'],
                    use_llmlingua2=config.llmlingua_config['use_llmlingua2'],
                    llmlingua2_config=config.llmlingua2_config
                )
            else:
                self._compressor = PromptCompressor(
                    model_name=model_path,
                    device_map=config.llmlingua_config['device_map']
                )
            canonical_model_name = self._canonical_model_name(str(model_path))
            if canonical_model_name is not None:
                self._compressor.model_name = canonical_model_name
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LlmLingua2Compressor: {str(e)}")

    @staticmethod
    def _canonical_model_name(model_name: str) -> Optional[str]:
        lower_name = model_name.lower()
        if "bert-base-multilingual-cased" in lower_name:
            return "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
        if "xlm-roberta-large" in lower_name:
            return "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
        if lower_name.endswith("/llmlingua2") or lower_name.endswith("\\llmlingua2") or "llmlingua2" in lower_name:
            return "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
        return None

    def compress(
        self,
        messages: List[Dict[str, str]],
        tokenizer: Union[PreTrainedTokenizerBase, Any, None],
    ) -> List[Dict[str, str]]:
        # TODO: Consider adding an extra field in the message, compressed_content, and put the compressed content in this field while keeping content unchanged.
        """
        Compress the content of each message.

        Args:
            messages: List of message dicts containing 'role' and 'content'.
            tokenizer: Tokenizer to check token length after compression.

        Returns:
            List of messages with compressed content.
        """
        max_secondary_attempts = 3

        def token_len(text: str) -> Union[int, str]:
            if tokenizer is None:
                return "n/a"
            try:
                return len(tokenizer.encode(text))
            except Exception:
                return "err"

        def preview(text: str, limit: int = 200) -> str:
            compact = " ".join(text.split())
            if len(compact) <= limit:
                return compact
            return compact[:limit] + "..."

        for mes in messages:
            content = mes.get('content', '')
            if not content or not content.strip():
                continue

            compress_config = {
                'context': [content],
                **self.config.compress_config
            }

            try:
                comp_content = self._compressor.compress_prompt(**compress_config)['compressed_prompt']
            except Exception as e:
                print(
                    "compress error, skip this message: "
                    f"{type(e).__name__}: {e} "
                    f"| stage=primary token_len={token_len(content)} "
                    f"| preview={preview(content)}"
                )
                comp_content = content

            if tokenizer is not None:
                try:
                    attempt = 0
                    prev_token_len = len(tokenizer.encode(comp_content))
                    while (
                        prev_token_len >= 512
                        and comp_content.strip()
                        and attempt < max_secondary_attempts
                    ):
                        new_compress_config = {
                            'context': [comp_content],
                            **self.config.compress_config
                        }
                        new_content = self._compressor.compress_prompt(**new_compress_config)['compressed_prompt']
                        new_token_len = len(tokenizer.encode(new_content))
                        if new_token_len >= prev_token_len:
                            break
                        comp_content = new_content
                        prev_token_len = new_token_len
                        attempt += 1
                except Exception as e:
                    print(
                        "secondary compress error: "
                        f"{type(e).__name__}: {e} "
                        f"| stage=secondary token_len={token_len(comp_content)} "
                        f"| preview={preview(comp_content)}"
                    )

            if comp_content.strip():
                mes['content'] = comp_content.strip()

        return messages

    @property
    def inner_compressor(self):
        """
        Access the underlying PromptCompressor instance directly.
        """
        return self._compressor
