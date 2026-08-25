"""Instance generation stage of SELF-INSTRUCT.

Realizes ``§2 / Alg-4`` (paper.md §2.2 line 41, "Input first Approach") and
``§2 / Alg-5`` (paper.md §2.2 line 43, "Output-first Approach"). The third step of the
four-step data-generation pipeline (§2.2 line 35): generate the ``(X, Y)`` instances for
a tagged instruction. Non-classification tasks use the input-first Table 7 template
(generate the input fields first, then the output); classification tasks use the
output-first Table 8 template (generate the class label first, then condition the input
on each label, so the inputs are not biased toward one label -- §2.2 line 43). The
dispatching helper routes on ``task.is_classification`` (the Alg-3 output), matching
§2.2 line 43: "We apply the output-first approach to the classification tasks
identified in the former step, and the input-first approach to the remaining
non-classification tasks."

Both prompts share the Table 4 row "Generating instances" hyperparameter set (paper.md
line 311): a deterministic decode (``temperature=0``, ``top_p=0``) with
``presence_penalty=1.5``, a 300-token budget, and the ``["Task:"]`` stop.

The in-context demonstration blocks are FIXED verbatim blocks (the paper is silent on
how in-context examples are chosen for instance generation, and the SELF-INSTRUCT
reference repo uses fixed prompt files). They are encoded verbatim from the reference
repository's ``self_instruct/templates/instance_gen_template.py`` --
``input_first_template_for_gen`` (Table 7, paper.md lines 404-444) and
``output_first_template_for_clf`` (Table 8, paper.md lines 452-500) -- the authoritative
sources (the paper's Table 7/8 abbreviate them with ``...`` ellipses). Each block ends
with the bare ``Task:`` marker; the target instruction is appended as
``{template} {instruction.strip()}\\n`` (matching the reference repo
``generate_instances.py``).

API surface: ``client.completions.create(...) -> Completion`` with
``response.choices[0].text`` (context7 ``/openai/openai-python``; SELF-INSTRUCT
reference repo ``gpt3_api.py``). The model is the paper's ``davinci`` (§3 line 53); the
``lm_client`` is injected by the caller, so no live key is needed here.
"""

import re

from .data import Instance, Task

# Table 4 row "Generating instances" (paper.md line 311). ``model = "davinci"``
# (§3 line 53). Shared by Alg-4 (input-first) and Alg-5 (output-first) -- both are the
# "Generating instances" stage. Deterministic decode (temp 0, top_p 0);
# presence_penalty 1.5 encourages diverse instance content; 300-token budget; the
# ``Task:`` stop ends generation before the model hallucinates a next task block.
INSTANCE_GEN_PARAMS: dict = {
    "model": "davinci",
    "temperature": 0,
    "top_p": 0,
    "frequency_penalty": 0,
    "presence_penalty": 1.5,
    "max_tokens": 300,
    "stop": ["Task:"],
}

# --- Fixed verbatim in-context demonstration blocks ---------------------------
# Encoded verbatim from the SELF-INSTRUCT reference repository's
# ``self_instruct/templates/instance_gen_template.py`` -- ``input_first_template_for_gen``
# (the authoritative Table 7 source; paper.md lines 404-444 abbreviates it with ``...``).
# The block ends with the bare ``Task:`` marker; the caller appends the target
# instruction (Alg-4 step 1).
INPUT_FIRST_TABLE7_TEMPLATE: str = '''Come up with examples for the following tasks. Try to generate multiple examples when possible. If the task doesn't require additional input, you can generate the output directly.

Task: Which exercises are best for reducing belly fat at home?
Output:
- Lying Leg Raises
- Leg In And Out
- Plank
- Side Plank
- Sit-ups

Task: Extract all the country names in the paragraph, list them separated by commas.
Example 1
Paragraph: Dr. No is the sixth novel by the English author Ian Fleming to feature his British Secret Service agent James Bond. Written at Fleming's Goldeneye estate in Jamaica, it was first published in the United Kingdom by Jonathan Cape in 1958. In the novel Bond looks into the disappearance in Jamaica of two fellow MI6 operatives who had investigating Doctor No. Bond travels to No's Caribbean island and meets Honeychile Rider, who is there to collect shells. They are captured and taken to a luxurious facility carved into a mountain. The character of Doctor No, the son of a German missionary and a Chinese woman, was influenced by Sax Rohmer's Fu Manchu stories. Dr. No was the first of Fleming's novels to face widespread negative reviews in Britain, but it was received more favourably in the United States.
Output: English, British, Jamaica, the United Kingdom, German, Chinese, Britain, the United States.

Task: Converting 85 F to Celsius.
Output: 85°F = 29.44°C

Task: Sort the given list ascendingly.
Example 1
List: [10, 92, 2, 5, -4, 92, 5, 101]
Output: [-4, 2, 5, 5, 10, 92, 92, 101]
Example 2
Input 2 - List: [9.99, 10, -5, -1000, 5e6, 999]
Output: [-1000, -5, 9.99, 10, 999, 5e6]

Task: Suggest a better and more professional rephrasing of the following sentence.
Example 1
Sentence: This house is surprisingly not constructed very well, and you probably need more money to fix it after you buy it. If you ask me, I would suggest you to consider other candidates.
Output: This house does not seem to be constructed well, so you may need to spend more money to fix it after you purchase it. I would suggest that you look at other properties.
Example 2
Sentence: Just so you know, we did an experiment last week and found really surprising results language model can improve itself!
Output: Our experiments last week demonstrated surprising results, proving that the language model can improve itself.

Task: Read the following paragraph and answer a math question about the paragraph. You need to write out the calculation for getting the final answer.
Example 1
Paragraph: Gun violence in the United States results in tens of thousands of deaths and injuries annually, and was the leading cause of death for children 19 and younger in 2020. In 2018, the most recent year for which data are available as of 2021, the Centers for Disease Control and Prevention's (CDC) National Center for Health Statistics reports 38,390 deaths by firearm, of which 24,432 were by suicide. The rate of firearm deaths per 100,000 people rose from 10.3 per 100,000 in 1999 to 12 per 100,000 in 2017, with 109 people dying per day or about 14,542 homicides in total, being 11.9 per 100,000 in 2018. In 2010, there were 19,392 firearm-related suicides, and 11,078 firearm-related homicides in the U.S. In 2010, 358 murders were reported involving a rifle while 6,009 were reported involving a handgun; another 1,939 were reported with an unspecified type of firearm. In 2011, a total of 478,400 fatal and nonfatal violent crimes were committed with a firearm.
Question: How many more firearm-related deaths were there in 2018 compared to 2010?
Output:
38390 - (19392 + 11078) = 38390 - 30470 = 7920.
So, in 2018, there were 7920 more deaths by firearm than in 2010.

Task: Write Python code to solve this leetcode problem.
Example 1
Problem: You are given two non-empty linked lists representing two non-negative integers. The digits are stored in reverse order, and each of their nodes contains a single digit. Add the two numbers and return the sum as a linked list. You may assume the two numbers do not contain the leading zero, except the number 0 itself.
Output:
class Solution(object):
    def addTwoNumbers(self, l1, l2):
        carry = 0
        root = n = ListNode(0)
        while l1 or l2 or carry:
            v1 = v2 = 0
            if l1:
                v1 = l1.val
                l1 = l1.next
            if l2:
                v2 = l2.val
                l2 = l2.next
            carry, val = divmod(v1+v2+carry, 10)
            n.next = ListNode(val)
            n = n.next
        return root.next

Task: Solve the equation and find the value of X. Show your steps.
Example 1
Equation: 10X + 5 = 10
Output: 10X = 5,  X = 0.5
Example 2
Equation: X + Y + 120 = 100
Output: X + Y = -20, X = -20 - Y

Task: Write a program to compute the sum of integers from k to n.
Output:
def sum(k, n):
    sum = 0
    for i in range(k, n+1):
        sum += i
    return sum

Task: Select the oldest person from the given list.
Example 1
List: George Washington, Confucius, Michael Jordan, Michelangelo
Output: Confucious
Example 2
List: Alan Turing, Geoffrey Hinton, Yann LeCun, Yoshua Bengio
Output: Alan Turing

Task: Turn down a job offer by sending an email to a recruiter explaining the reason.
Output: Hi [Recruiter],
Thank you so much for the generous offer to join your team. As we discussed, I've admired the company for a number of years, and am a proud endorser of its products. However, after further consideration of where I currently am in my career, I've decided to accept an offer at another company.
I would love to stay in touch with you and have already started following you on [Social Media Platform]. Again, thank you so much for your time and consideration.
Thanks again,
[Your Name]

Task:'''

# Encoded verbatim from ``self_instruct/templates/instance_gen_template.py`` --
# ``output_first_template_for_clf`` (the authoritative Table 8 source; paper.md lines
# 452-500 abbreviates it with ``...``). The block ends with the bare ``Task:`` marker;
# the caller appends the target instruction (Alg-5 step 1).
OUTPUT_FIRST_TABLE8_TEMPLATE: str = '''Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label.

Task: Classify the sentiment of the sentence into positive, negative, or mixed.
Class label: mixed
Sentence: I enjoy the flavor of the restaurant but their service is too slow.
Class label: Positive
Sentence: I had a great day today. The weather was beautiful and I spent time with friends and family.
Class label: Negative
Sentence: I was really disappointed by the latest superhero movie. I would not recommend it to anyone.

Task: Given a dialogue, classify whether the user is satisfied with the service. You should respond with "Satisfied" or "Unsatisfied".
Class label: Satisfied
Dialogue:
- Agent: Thank you for your feedback. We will work to improve our service in the future.
- Customer: I am happy with the service you provided. Thank you for your help.
Class label: Unsatisfied
Dialogue:
- Agent: I am sorry we will cancel that order for you, and you will get a refund within 7 business days.
- Customer: oh that takes too long. I want you to take quicker action on this.

Task: Given some political opinions, classify whether the person belongs to Democrats or Republicans.
Class label: Democrats
Opinion: I believe that everyone should have access to quality healthcare regardless of their income level.
Class label: Republicans
Opinion: I believe that people should be able to keep more of their hard-earned money and should not be taxed at high rates.

Task: Tell me if the following email is a promotion email or not.
Class label: Promotion
Email: Check out our amazing new sale! We've got discounts on all of your favorite products.
Class label: Not Promotion
Email: We hope you are doing well. Let us know if you need any help.

Task: Detect if the Reddit thread contains hate speech.
Class label: Hate Speech
Thread: All people of color are stupid and should not be allowed to vote.
Class label: Not Hate Speech
Thread: The best way to cook a steak on the grill.

Task:  Does the information in the document supports the claim? You can answer "Support" or "Unsupport".
Class label: Unsupport
Document: After a record-breaking run that saw mortgage rates plunge to all-time lows and home prices soar to new highs, the U.S. housing market finally is slowing. While demand and price gains are cooling, any correction is likely to be a modest one, housing economists and analysts say. No one expects price drops on the scale of the declines experienced during the Great Recession.
Claim: The US housing market is going to crash soon.
Class label: Support
Document: The U.S. housing market is showing signs of strain, with home sales and prices slowing in many areas. Mortgage rates have risen sharply in recent months, and the number of homes for sale is increasing. This could be the beginning of a larger downturn, with some economists predicting a potential housing crash in the near future.
Claim: The US housing market is going to crash soon.

Task: Answer the following multiple-choice question. Select A, B, C, or D for the final answer.
Class label: C
Question: What is the capital of Germany?
A. London
B. Paris
C. Berlin
D. Rome
Class label: D
Question: What is the largest planet in our solar system?
A) Earth
B) Saturn
C) Mars
D) Jupiter
Class label: A
Question: What is the process by which plants make their own food through photosynthesis?
A) Respiration
B) Fermentation
C) Digestion
D) Metabolism
Class label: B
Question: Who wrote the novel "The Great Gatsby"?
A) Ernest Hemingway
B) F. Scott Fitzgerald
C) J.D. Salinger
D) Mark Twain

Task: You need to read a code and detect if there is a syntax error or not. Output true if there is an error, output false if there is not.
Class label: true
Code:
def quick_sort(arr):
    if len(arr) < 2
        return arr
Class label: False
Code:
def calculate_average(numbers):
    total = 0
    for number in numbers:
        total += number
    return total / len(numbers)

Task: You are provided with a news article, and you need to identify all the categories that this article belongs to. Possible categories include Sports and Politics. Output its categories one by one, separated by a comma.
Class label: Sports
Article: The Golden State Warriors have won the NBA championship for the second year in a row.
Class label: Politics
Article: The United States has withdrawn from the Paris Climate Agreement.
Class label: Politics, Sports
Article: The government has proposed cutting funding for youth sports programs.

Task: Given a credit card statement, the cardholder's spending habits, and the account balance, classify whether the cardholder is at risk of defaulting on their payments or not.
Class label: At risk
Credit card statement: Purchases at high-end clothing stores and luxury hotels.
Cardholder's spending habits: Frequent purchases at luxury brands and high-end establishments.
Account balance: Over the credit limit and multiple missed payments.
Class label: Not at risk
Credit card statement: Purchases at grocery stores and gas stations.
Cardholder's spending habits: Regular purchases for necessary expenses and occasional dining out.
Account balance: Slightly below the credit limit and no missed payments.

Task: Given a social media post, the hashtags used, and a topic. classify whether the post is relevant to the topic or not.
Class label: Relevant
Post: I can't believe the government is still not taking action on climate change. It's time for us to take matters into our own hands.
Hashtags: #climatechange #actnow
Topic: Climate change
Class label: Not relevant
Post: I just bought the new iPhone and it is amazing!
Hashtags: #apple #technology
Topic: Travel

Task: The answer will be 'yes' if the provided sentence contains an explicit mention that answers the given question. Otherwise, answer 'no'.
Class label: Yes
Sentence: Jack played basketball for an hour after school.
Question: How long did Jack play basketball?
Class label: No
Sentence: The leaders of the Department of Homeland Security now appear before 88 committees and subcommittees of Congress.
Question: How often are they required to appear?

Task: Tell me what's the second largest city by population in Canada.
Class label: Montreal

Task: Classifying different types of mathematical equations, such as linear, and quadratic equations, based on the coefficients and terms in the equation.
Class label: Linear equation
Equation: y = 2x + 5
Class label: Quadratic equation
Equation: y = x^2 - 4x + 3

Task: Tell me the first number of the given list.
Class label: 1
List: 1, 2, 3
Class label: 2
List: 2, 9, 10

Task: Which of the following is not an input type? (a) number (b) date (c) phone number (d) email address (e) all of these are valid inputs.
Class label: (e)

Task:'''


def _build_instance_prompt(template: str, target_instruction: str) -> str:
    """Append the target instruction to a Table 7/8 template ending in ``Task:``.

    Matches the reference repo ``generate_instances.py`` assembly:
    ``template + " " + instruction.strip() + "\\n"``. The verbatim template ends with
    the bare ``Task:`` marker; the target instruction follows it as the task body whose
    instances the model generates.

    Args:
        template: ``INPUT_FIRST_TABLE7_TEMPLATE`` or ``OUTPUT_FIRST_TABLE8_TEMPLATE``.
        target_instruction: The instruction to instantiate.

    Returns:
        The full prompt for the Completions call.
    """
    return template + " " + target_instruction.strip() + "\n"


# --- Alg-4 parser (input-first) ----------------------------------------------
# An input-first continuation is a sequence of example blocks. Each block is either:
#   (a) a bare ``Output: <Y>`` (no input field -> ``X=""``; §2.1 line 31 / Table 7
#       caption line 447: "For instructions that don't require additional input, the
#       output is allowed to be generated directly"), or
#   (b) an ``Example N`` header followed by an input field (``Paragraph:``, ``List:``,
#       ``Sentence:``, ``Equation:``, ``Question:``, ``Problem:``, ...) and then
#       ``Output: <Y>``. The text between the example header and ``Output:`` is ``X``.
# The parsing logic mirrors the SELF-INSTRUCT reference repo's
# ``prepare_for_finetuning.py::parse_instances_for_generation_task`` +
# ``parse_input_output`` -- the authoritative source for the Alg-4 step-4 parser
# (the plan's Alg-4 step 4 describes its behaviour; the repo is the concrete mechanic).
def parse_input_first_block(text: str) -> list[Instance]:
    """Parse an input-first continuation into ``(X, Y)`` pairs (Alg-4 step 4).

    The continuation is first split on ``Example N`` markers (each chunk is one
    instance); if there are no ``Example N`` markers but an ``Output:`` is present, the
    whole continuation is treated as a single instance. Each chunk is then split on
    ``Output:`` -- the text before it is ``X`` (with any ``Input:`` prefix stripped),
    the text after it is ``Y``. A chunk without ``Output:`` is discarded (Alg-4
    boundary: "No ``Output:`` marker in the continuation -> discard the block").

    Args:
        text: ``response.choices[0].text`` -- the model's continuation for a
            non-classification instruction under the Table 7 prompt.

    Returns:
        The parsed ``(X, Y)`` pairs. ``X`` defaults to ``""`` for instructions that
        need no additional input (§2.1 line 31). Empty input is preserved, not filtered
        (Alg-4 boundary note).
    """
    if not text:
        return []
    raw = text.strip()
    instances: list[Instance] = []
    # If the continuation uses ``Example N`` headers, each delimits one instance chunk
    # (reference repo: ``re.split(r"Example\s?\d*\.?", raw_text)``).
    if re.findall(r"Example\s?\d*\.?", raw):
        chunk_texts = re.split(r"Example\s?\d*\.?", raw)
        for chunk in chunk_texts:
            pair = _parse_one_input_output(chunk)
            if pair is not None:
                instances.append(pair)
    elif re.findall(r"Output\s*\d*\s*:", raw):
        # No ``Example N`` markers but an ``Output:`` exists -> a single input/output
        # pair (reference repo branch).
        pair = _parse_one_input_output(raw)
        if pair is not None:
            instances.append(pair)
    # Else: no ``Example N`` and no ``Output:`` -> not a valid instance block -> [].
    return instances


def _parse_one_input_output(chunk: str) -> Instance | None:
    """Parse one example chunk into a single ``(X, Y)`` pair.

    Mirrors the reference repo ``parse_input_output``. Splits the chunk on the
    ``Output:`` marker: text before = ``X`` (with a leading ``Input:`` prefix
    stripped), text after = ``Y``. Guards against the model emitting a second
    ``Input:`` inside the output by truncating ``Y`` at the next ``Input:``. Returns
    ``None`` for chunks with no ``Output:`` or an empty ``Y``.

    The input field labels themselves (``Paragraph:``, ``List:``, ``Sentence:``,
    ``Equation:``, ``Question:``, ``Problem:``) are kept as part of ``X`` -- only the
    ``Input:`` bookkeeping prefix is stripped (matching the reference repo, which
    applies ``re.sub(r"^Input\\s*\\d*\\s*:", "", inst_input)``).
    """
    chunk = chunk.strip()
    if not re.findall(r"Output\s*\d*\s*:", chunk):
        return None
    parts = re.split(r"Output\s*\d*\s*:", chunk, maxsplit=1)
    raw_x = parts[0].strip()
    raw_y = parts[1].strip() if len(parts) > 1 else ""
    # Guard: if the model emits a second ``Input:`` inside the output, truncate Y there
    # (reference repo: avoid multiple input/output pairs in one chunk).
    if re.findall(r"Input\s*\d*\s*:", raw_y):
        raw_y = re.split(r"Input\s*\d*\s*:", raw_y, maxsplit=1)[0].strip()
    # Strip a leading ``Input:`` / ``Input N:`` prefix from X (the only bookkeeping
    # token removed; field labels like ``Paragraph:`` stay).
    raw_x = re.sub(r"^Input\s*\d*\s*:", "", raw_x).strip()
    if not raw_y:
        return None
    return (raw_x, raw_y)


# --- Alg-5 parser (output-first) ---------------------------------------------
# An output-first continuation is a sequence of label-first blocks. Each block opens
# with ``Class label: <Y>`` and is followed (optionally) by an input field
# (``Sentence:``, ``Dialogue:``, ``Email:``, ``Opinion:``, ``Thread:``, ``Document:`` +
# ``Claim:``, ``Question:``, ``Code:``, ``Article:``, ``Post:`` + ``Hashtags:`` +
# ``Topic:``, ``Equation:``, ``List:``, ``Credit card statement:`` + ..., etc.) which
# is ``X`` conditioned on that label. If no input field follows (a label-only task,
# Table 8 header line 450: "If the task doesn't require input, just generate the
# correct class label"), then ``X = ""``. The parsing logic mirrors the reference
# repo's ``prepare_for_finetuning.py::parse_instances_for_classification_task`` -- the
# authoritative source for the Alg-5 step-4 parser.
def parse_output_first_block(text: str) -> list[Instance]:
    """Parse an output-first continuation into ``(X, Y)`` pairs (Alg-5 step 4).

    The label-first design (§2.2 line 43) means each ``Class label:`` opens a new pair.
    Each ``Class label:`` block is split on its first newline: the first line is the
    class label ``Y``; the remainder is the label-conditioned input ``X`` (``""`` for
    label-only tasks). The pairing ``<label Y> -> <input X conditioned on Y>`` is
    preserved (Alg-5 boundary: never re-pair).

    Args:
        text: ``response.choices[0].text`` -- the model's continuation for a
            classification instruction under the Table 8 prompt.

    Returns:
        The parsed ``(X, Y)`` pairs, with ``Y`` the class label and ``X`` the
        label-conditioned input (``""`` when the task needs no input). Empty input is
        preserved (Table 8 header line 450). Empty list if the model emitted no
        ``Class label:`` block.
    """
    if not text:
        return []
    # Reference repo: ``if not "Class label:" in raw_text: return []``.
    if "Class label:" not in text:
        return []
    instances: list[Instance] = []
    # Each ``Class label:`` block (the text following one marker, up to the next).
    for block in text.split("Class label:")[1:]:
        block = block.strip()
        if not block:
            continue
        # Split on the FIRST newline only: first line = label (Y), rest = input (X)
        # (reference repo: ``fields = instance_text.split("\n", 1)``).
        fields = block.split("\n", 1)
        if len(fields) == 2:
            class_label = fields[0].strip()
            input_text = fields[1].strip()
        else:
            # Single-line block: label only, no input field (Table 8 header line 450).
            class_label = fields[0].strip()
            input_text = ""
        instances.append((input_text, class_label))
    return instances


# --- Public generation entry points ------------------------------------------
def generate_instances_input_first(
    lm_client, target_instruction: str, incontext_examples: str | list
) -> list[Instance]:
    """Generate ``(X, Y)`` instances for a non-classification instruction via the
    input-first Table 7 approach (§2 / Alg-4).

    Args:
        lm_client: An OpenAI client whose Completions surface is used as
            ``lm_client.completions.create(...)`` (bound to ``model="davinci"``).
        target_instruction: The non-classification instruction to instantiate.
        incontext_examples: The FIXED verbatim Table 7 in-context demonstration block.
            Accepts either the template string directly (the canonical form -- pass
            ``INPUT_FIRST_TABLE7_TEMPLATE``) or a list whose first element is that
            string (kept permissive to match the ``str | list`` signature in the plan).

    Returns:
        The parsed ``(X, Y)`` pairs. ``X`` may be ``""`` for instructions that need no
        additional input (§2.1 line 31). Empty list if the model emitted no valid
        ``Output:`` block.
    """
    template = _coerce_template(incontext_examples, INPUT_FIRST_TABLE7_TEMPLATE)
    prompt = _build_instance_prompt(template, target_instruction)
    response = lm_client.completions.create(prompt=prompt, **INSTANCE_GEN_PARAMS)
    continuation = response.choices[0].text
    return parse_input_first_block(continuation)


def generate_instances_output_first(
    lm_client, target_instruction: str, incontext_examples: str | list
) -> list[Instance]:
    """Generate ``(X, Y)`` instances for a classification instruction via the
    output-first Table 8 approach (§2 / Alg-5).

    The label-first design (§2.2 line 43) first generates the class labels and then
    conditions the input on each label, so the generated inputs are not biased toward
    one label.

    Args:
        lm_client: An OpenAI client whose Completions surface is used as
            ``lm_client.completions.create(...)`` (bound to ``model="davinci"``).
        target_instruction: The classification instruction to instantiate.
        incontext_examples: The FIXED verbatim Table 8 in-context demonstration block
            (pass ``OUTPUT_FIRST_TABLE8_TEMPLATE``), or a one-element list wrapping it.

    Returns:
        The parsed ``(X, Y)`` pairs, with ``Y`` the class label and ``X`` the
        label-conditioned input (``""`` for label-only tasks). Empty list if the model
        emitted no ``Class label:`` block.
    """
    template = _coerce_template(incontext_examples, OUTPUT_FIRST_TABLE8_TEMPLATE)
    prompt = _build_instance_prompt(template, target_instruction)
    response = lm_client.completions.create(prompt=prompt, **INSTANCE_GEN_PARAMS)
    continuation = response.choices[0].text
    return parse_output_first_block(continuation)


def generate_instances(
    lm_client,
    task: Task,
    incontext_examples_input_first: str | list,
    incontext_examples_output_first: str | list,
) -> list[Instance]:
    """Dispatch instance generation on ``task.is_classification`` (§2.2 line 43).

    Classification tasks (``is_classification is True``, as tagged by Alg-3) use the
    output-first Alg-5 path; all other tasks use the input-first Alg-4 path.

    Args:
        lm_client: An OpenAI client bound to ``model="davinci"``.
        task: The tagged task whose ``instruction`` is to be instantiated. Its
            ``is_classification`` flag selects the path.
        incontext_examples_input_first: The FIXED Table 7 in-context block (Alg-4).
        incontext_examples_output_first: The FIXED Table 8 in-context block (Alg-5).

    Returns:
        The parsed ``(X, Y)`` instances for ``task.instruction``.
    """
    if task.is_classification:
        return generate_instances_output_first(
            lm_client, task.instruction, incontext_examples_output_first
        )
    return generate_instances_input_first(
        lm_client, task.instruction, incontext_examples_input_first
    )


def _coerce_template(incontext_examples: str | list, default: str) -> str:
    """Resolve the ``str | list`` in-context-examples argument to the template string.

    The canonical call passes the verbatim template string directly; the ``list`` arm
    accepts a one-element list wrapping it (per the ``str | list`` plan signature). If
    an empty value is passed, fall back to the module's verbatim default -- the FIXED
    demonstration block is always used (the paper is silent on per-call sampling and
    the reference repo uses a fixed prompt file).
    """
    if isinstance(incontext_examples, str) and incontext_examples:
        return incontext_examples
    if isinstance(incontext_examples, list) and incontext_examples:
        first = incontext_examples[0]
        if isinstance(first, str) and first:
            return first
    return default
