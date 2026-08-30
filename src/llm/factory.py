"""Provider registry + factory.

Vendors register themselves here (name -> class). `create()` maps a
`ProviderConfig.vendor` string to a concrete provider. Adding a vendor is one
`register()` call — no caller in the codebase changes.
"""

from __future__ import annotations

from typing import Dict, Type

from .provider import LLMProvider


class ProviderFactory:
    _registry: Dict[str, Type[LLMProvider]] = {}

    @classmethod
    def register(cls, vendor: str, provider_cls: Type[LLMProvider]) -> None:
        cls._registry[vendor] = provider_cls

    @classmethod
    def registered_vendors(cls) -> list:
        return sorted(cls._registry)

    @classmethod
    def create(cls, config: "ProviderConfig") -> LLMProvider:  # noqa: F821
        try:
            provider_cls = cls._registry[config.vendor]
        except KeyError:
            raise ValueError(
                f"Unknown LLM vendor '{config.vendor}'. "
                f"Registered vendors: {cls.registered_vendors()}. "
                "Implement LLMProvider and call ProviderFactory.register(...) to add one."
            )
        return provider_cls.from_config(config)


def _register_builtins() -> None:
    # Imported lazily to avoid a circular import at module load.
    from .providers import GroqProvider, OllamaProvider

    ProviderFactory.register("groq", GroqProvider)
    ProviderFactory.register("ollama", OllamaProvider)


_register_builtins()
