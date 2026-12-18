"""Native Ministral LAST pooling with its native checkpoint weight loader.

The generic pooling adapter guesses a model prefix BEFORE converting native
Mistral names. This wrongly turns output.weight into model.lm_head.weight.
Keep the original Pixtral routing and original Mistral name/rotary conversion;
only bypass that prefix guess. No backbone tensor or forward pass is changed.
"""

from types import MethodType

from vllm.model_executor.models.adapters import as_embedding_model
from vllm.model_executor.models.mistral import MistralForCausalLM
from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration


class NativeMinistralForEmbedding(as_embedding_model(PixtralForConditionalGeneration)):
    def load_weights(self, weights):
        original = self.language_model.load_weights
        self.language_model.load_weights = MethodType(
            MistralForCausalLM.load_weights, self.language_model
        )
        try:
            return PixtralForConditionalGeneration.load_weights(self, weights)
        finally:
            self.language_model.load_weights = original


class FeatureWorkerRegistration:
    """Import this module in each spawned worker before architecture lookup."""

    pass


from vllm import ModelRegistry  # noqa: E402

ModelRegistry.register_model(
    "NativeMinistralForEmbedding", "raps.ministral_embedding:NativeMinistralForEmbedding"
)
