import logging
from typing import Optional, Tuple
import numpy as np
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):

    @abstractmethod
    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        pass


class DoubaoEmbeddingProvider(EmbeddingProvider):

    def __init__(self, model: str, api_key: str, api_base: str):
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self._dimension = 1536

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=self.model,
                openai_api_key=self.api_key,
                openai_api_base=self.api_base,
                temperature=0.0,
            )
            resp = llm.client.embeddings.create(model=self.model, input=text)
            vec = np.array(resp.data[0].embedding, dtype=np.float32)
            self._dimension = len(vec)
            return vec
        except Exception as e:
            logger.debug(f"Doubao embedding接口不可用: {e}")
            return None

    def get_dimension(self) -> int:
        return self._dimension


class OpenAIEmbeddingProvider(EmbeddingProvider):

    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key
        self._dimension = 1536 if "3-small" in model else 3072

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        try:
            import openai
            if self.api_key:
                openai.api_key = self.api_key

            response = openai.embeddings.create(
                model=self.model,
                input=text
            )
            vec = np.array(response.data[0].embedding, dtype=np.float32)
            self._dimension = len(vec)
            return vec
        except Exception as e:
            logger.warning(f"OpenAI embedding接口调用失败: {e}")
            return None

    def get_dimension(self) -> int:
        return self._dimension


class HuggingFaceEmbeddingProvider(EmbeddingProvider):

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dimension = 384

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
            except ImportError:
                logger.error("需要安装sentence-transformers: pip install sentence-transformers")
                raise
        return self._model

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        try:
            model = self._load_model()
            vec = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
            return vec.astype(np.float32)
        except Exception as e:
            logger.warning(f"HuggingFace embedding失败: {e}")
            return None

    def get_dimension(self) -> int:
        return self._dimension


def get_embedding_provider(
    provider_type: str = "auto",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None
) -> Optional[EmbeddingProvider]:
    if provider_type == "doubao" or (provider_type == "auto" and api_base and "volces.com" in api_base):
        if model and api_key and api_base:
            provider = DoubaoEmbeddingProvider(model, api_key, api_base)

            test_vec = provider.get_embedding("test")
            if test_vec is not None:
                return provider
            logger.warning("Doubao embedding接口不可用，将使用回退策略")

    if provider_type == "openai" or (provider_type == "auto" and api_key):
        if model:
            provider = OpenAIEmbeddingProvider(model, api_key)
            test_vec = provider.get_embedding("test")
            if test_vec is not None:
                return provider

    if provider_type == "huggingface":
        provider = HuggingFaceEmbeddingProvider(model or "sentence-transformers/all-MiniLM-L6-v2")
        test_vec = provider.get_embedding("test")
        if test_vec is not None:
            return provider

    return None
