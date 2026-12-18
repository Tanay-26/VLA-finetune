"""A vision-language-action (VLA) fine-tuning pipeline for robot manipulation.

The package covers the whole loop:

``vla.data``
    parsing LIBERO-format HDF5 demonstrations - variable-length episodes - into
    one fixed schema, per-dimension action normalisation and OpenVLA-style
    action tokenisation.
``vla.models``
    a compact VLA (ViT vision encoder + causal LM decoder over action tokens)
    built from HuggingFace Transformers components, with PEFT LoRA wiring.
``vla.train`` / ``vla.evaluate``
    seeded training with checkpointing and Weights & Biases logging, and the
    OpenVLA evaluation protocol: offline action metrics plus closed-loop
    success rate over fixed evaluation seeds, scored at every checkpoint.
``vla.ablations``
    the LoRA-versus-baseline sweep that produces the headline table.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
