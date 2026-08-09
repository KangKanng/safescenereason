"""Prompt for detecting language-only shortcuts in multiple-choice items."""

from dataflow.prompts.base import InputField, OutputField, PromptSection, PromptTemplate


TEXT_ONLY_SHORTCUT_PROMPT = PromptTemplate(
    name="text_only_shortcut",
    requires_image=False,
    input_fields=[
        InputField("question", "{QUESTION}", "sft_qa.question"),
        InputField("options", "{OPTIONS}", "sft_qa.options"),
    ],
    output_key="text_only_shortcut_output",
    output_fields=[
        OutputField("predicted_option", "string"),
        OutputField("confidence", "number"),
        OutputField("shortcut_description", "string"),
    ],
    sections=[
        PromptSection(
            title="Role",
            title_level=2,
            text="""Answer the multiple-choice question without access to its image, caption,
reference answer, or reasoning trace. Use only wording, common knowledge, option construction,
and unintended clues. Do not assume an image beyond what the question explicitly states.""",
        ),
        PromptSection(
            title="Output Contract",
            title_level=2,
            text="""Return exactly:

```json
{
  "text_only_shortcut_output": {
    "predicted_option": "A",
    "confidence": 0.0,
    "shortcut_description": "Briefly state the language or option clue used; empty if guessing."
  }
}
```

`predicted_option` must be A, B, C, or D. `confidence` must be between 0 and 1.
Use high confidence only when the answer is recoverable without seeing the image.""",
        ),
        PromptSection(
            title="Inputs",
            title_level=2,
            text="""`QUESTION = {QUESTION}`

`OPTIONS = {OPTIONS}`""",
        ),
    ],
)
