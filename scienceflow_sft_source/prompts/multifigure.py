"""Prompts for document-level multi-figure SFT generation."""

from dataflow.prompts.base import InputField, OutputField, PromptSection, PromptTemplate


SELECT_FIGURE_SET_PROMPT = PromptTemplate(
    name="select_figure_set",
    requires_image=True,
    input_fields=[InputField("figures", "{FIGURES}", "ordered figure metadata")],
    output_key="selection",
    output_fields=[OutputField("selected_sample_ids", "list"), OutputField("cross_figure_plan", "object")],
    sections=[
        PromptSection(title="Role", title_level=2, text="Select 2-4 substantively related figures from one document for one genuine multi-figure reasoning question."),
        PromptSection(title="Rules", title_level=2, text="""Images are attached in exactly the order listed in FIGURES. Select only IDs from the list. Every selected image must contribute necessary, non-duplicative evidence. Reject superficial panel hopping, repeated images, and sets where one image alone answers the likely question. If no valid set exists, return an empty selected_sample_ids list. Do not rely on unseen paper text."""),
        PromptSection(title="Output", title_level=2, text="""Return exactly:
```json
{"selection":{"selected_sample_ids":["id1","id2"],"cross_figure_plan":{"target":"...","figure_roles":{"id1":"necessary role","id2":"necessary role"},"reasoning_chain":["read id1 ...","combine with id2 ..."],"why_each_is_necessary":"..."}}}
```"""),
        PromptSection(title="Inputs", title_level=2, text="FIGURES = {FIGURES}"),
    ],
)


GENERATE_MULTIFIGURE_QA_PROMPT = PromptTemplate(
    name="generate_multifigure_qa",
    requires_image=True,
    input_fields=[
        InputField("figures", "{FIGURES}", "selected ordered figures"),
        InputField("plan", "{PLAN}", "cross-figure plan"),
        InputField("feedback", "{FEEDBACK}", "judge feedback"),
    ],
    output_key="multifigure_qa",
    output_fields=[
        OutputField("question", "string"), OutputField("reasoning_process", "string"),
        OutputField("answer", "string"), OutputField("options", "array"),
        OutputField("correct_option", "string"),
    ],
    sections=[
        PromptSection(title="Role", title_level=2, text="Generate one answerable multi-image SFT QA item from the attached figures."),
        PromptSection(title="Hard constraints", title_level=2, text="""The question must require evidence from at least two images. Refer to them unambiguously as Image 1, Image 2, etc. Each reasoning step must cite source_sample_ids and depend on earlier outputs where appropriate. Do not invent facts absent from the images or supplied captions. Removing any selected image must make the complete reasoning impossible.

Generate a four-option multiple-choice question. Return exactly four concise, non-empty, unique option strings without A/B/C/D prefixes. Exactly one option must be correct. Distractors must be plausible but visibly falsifiable only after combining evidence across the selected images; they must not be trivial, absurd, or removable using just one image. Do not use "all of the above" or "none of the above". Set `correct_option` to A, B, C, or D and set `answer` to the exact text of that option."""),
        PromptSection(title="Output", title_level=2, text="""Return exactly:
```json
{"multifigure_qa":{"question":"...","reasoning_process":"...","answer":"exact correct option text","answer_type":"multiple_choice","options":["option A text","option B text","option C text","option D text"],"correct_option":"B","reasoning_steps":[{"step_id":"S1","source_sample_ids":["id1"],"claim":"...","depends_on":[]}],"evidence_usage":{"id1":"necessary evidence","id2":"necessary evidence"}}}
```"""),
        PromptSection(title="Inputs", title_level=2, text="FIGURES = {FIGURES}\nPLAN = {PLAN}\nFEEDBACK = {FEEDBACK}"),
    ],
)


JUDGE_MULTIFIGURE_QA_PROMPT = PromptTemplate(
    name="judge_multifigure_qa",
    requires_image=True,
    input_fields=[InputField("figures", "{FIGURES}", "selected figures"), InputField("qa", "{QA}", "candidate QA")],
    output_key="multifigure_judgment",
    output_fields=[OutputField("accepted", "boolean"), OutputField("overall_score", "number")],
    sections=[
        PromptSection(title="Role", title_level=2, text="Strictly judge a multi-image QA item against the attached images."),
        PromptSection(title="Gate", title_level=2, text="""Accept only if factual, visually grounded, and genuinely multi-hop across at least two images. Test each image with a removal test: if removing it still permits the complete answer, that image is not necessary and the item fails. All cited sample IDs must be valid, every selected image must contribute, and caption-only shortcuts fail.

Also verify the MCQ contract: exactly four unique choices, one unambiguous correct answer, answer equals the correct option text, and plausible distractors. Set `single_image_shortcut_free=false` if viewing any one selected image is enough to identify the correct choice or eliminate all distractors. Such an item must be rejected."""),
        PromptSection(title="Output", title_level=2, text="""Return exactly:
```json
{"multifigure_judgment":{"accepted":true,"overall_score":0.9,"factual_correctness":0.9,"cross_figure_necessity":0.9,"option_quality":0.9,"all_images_necessary":true,"single_image_shortcut_free":true,"used_sample_ids":["id1","id2"],"reject_reasons":[],"feedback":"..."}}
```"""),
        PromptSection(title="Inputs", title_level=2, text="FIGURES = {FIGURES}\nQA = {QA}"),
    ],
)
