"""Prompt for converting verbose SFT answers into short answers or MCQs."""

from dataflow.prompts.base import InputField, OutputField, PromptSection, PromptTemplate


REFINE_SFT_QA_PROMPT = PromptTemplate(
    name="refine_sft_qa",
    requires_image=True,
    input_fields=[
        InputField("requested_mode", "{REQUESTED_MODE}", "cli.mode"),
        InputField("max_short_words", "{MAX_SHORT_WORDS}", "config.refine"),
        InputField("source_qa", "{SOURCE_QA}", "run.sft_qa"),
        InputField("question_spec", "{QUESTION_SPEC}", "run.compose_path"),
        InputField("figure_context", "{FIGURE_CONTEXT}", "run.sample"),
        InputField("retry_feedback", "{RETRY_FEEDBACK}", "local_validation"),
    ],
    output_key="refined_qa",
    output_fields=[
        OutputField("mode", "string"),
        OutputField("question", "string"),
        OutputField("answer", "string"),
        OutputField("options", "array"),
        OutputField("correct_option", "string"),
        OutputField("fidelity_check", "object"),
    ],
    sections=[
        PromptSection(
            title="Role",
            text="""You convert an already quality-approved visual question-answer pair into a concise multiple-choice item. Distill the source answer to its smallest self-contained core conclusion, use that conclusion as the correct option, and create three plausible but incorrect distractors. The attached image is a grounding reference, not permission to introduce extra facts.""",
        ),
        PromptSection(
            title="Mode selection",
            text="""`REQUESTED_MODE = {REQUESTED_MODE}`

- If it is `short`, return `short_answer`.
- If it is `mcq`, return `multiple_choice`.
- If it is `auto`, return `multiple_choice`. Select the single core conclusion that best answers the question; supporting observations belong in the question only when needed, never in the option text.

For this dataset, `auto` is intentionally a multiple-choice refinement mode.""",
        ),
        PromptSection(
            title="Fidelity rules",
            text="""1. Preserve every premise needed to make the source question answerable. In particular, retain definitions and mappings required by `question_spec.must_include`.
2. Preserve the source answer's core conclusion. Preserve decisive visual context in the question when it is needed to identify that conclusion.
3. Do not add a label expansion, identity, cause, mechanism, number, warning device, object, or condition that is absent from the source question and answer.
4. Do not strengthen cautious language such as `supports`, `suggests`, `is consistent with`, or `could` into certainty.
5. Remove scene-setting, repeated observations, generic visibility commentary, and restatements that are not needed for the conclusion.
6. Never mention internal paths, RREL identifiers, source answers, prompts, or refinement.
7. Return English because the source QA is English.""",
        ),
        PromptSection(
            title="Short-answer contract",
            text="""For `short_answer`:

- Keep the question unchanged unless a small edit is necessary for grammar or concision. Never remove a required premise.
- The answer must be one or two sentences and no more than {MAX_SHORT_WORDS} words.
- State a decisive visual observation and the conclusion directly.
- Set `options` to `[]` and `correct_option` to an empty string.""",
        ),
        PromptSection(
            title="Multiple-choice contract",
            text="""For `multiple_choice`:

- Keep the source question verbatim by default and do not embed the options in it. Only rewrite when required to remove an answer leak; if rewriting, copy every `question_spec.must_include` premise verbatim into the new question.
- Return exactly four concise option strings without A/B/C/D prefixes.
- Keep options focused on the core answer rather than imposing a fixed word limit. Options are answer choices, not full explanations: omit unnecessary evidence, rationale, and phrases such as `because`, `as shown`, or `indicating that`.
- Exactly one option must state the smallest self-contained core conclusion of the source answer. Remove hedging only when doing so does not strengthen the source claim.
- Create three genuinely confusable distractors on the same semantic axis as the correct answer. Prefer a nearby category, reversed comparison or trend, or one altered attribute/condition. Keep their grammar, specificity, and length similar to the correct option.
- Every distractor must be wrong under the source QA and image, but plausible before inspecting them. Never make a distractor absurd, irrelevant, partly correct, or merely a longer/shorter restatement of another option.
- Do not use `all of the above`, `none of the above`, overlapping choices, or trick wording.
- Put the correct option's letter (`A`, `B`, `C`, or `D`) in `correct_option`.
- Set `answer` to the exact correct option text. The caller will add the letter and render the options.""",
        ),
        PromptSection(
            title="Output contract",
            text="""Return one JSON object and no surrounding prose:

```json
{
  "refined_qa": {
    "mode": "short_answer or multiple_choice",
    "question": "...",
    "answer": "...",
    "options": [],
    "correct_option": "",
    "fidelity_check": {
      "core_conclusion_preserved": true,
      "visual_evidence_preserved": true,
      "required_premises_preserved": true,
      "no_new_facts": true
    }
  }
}
```""",
        ),
        PromptSection(
            title="Inputs",
            text="""`SOURCE_QA = {SOURCE_QA}`

`QUESTION_SPEC = {QUESTION_SPEC}`

`FIGURE_CONTEXT = {FIGURE_CONTEXT}`

`RETRY_FEEDBACK = {RETRY_FEEDBACK}`

If retry feedback is present, correct every listed contract violation while preserving the valid parts of the previous intent.""",
        ),
    ],
)
