# Olist Analyst Harness

An AI agent that answers business questions about real e-commerce data, and an
experiment that measures how much the **harness** around the model helps.

A harness is the ordinary code around a language model: it describes the data,
runs the code the model writes, returns the result, and checks for mistakes.

**Question:** AI analysts often make *silent errors*: the code runs, there is no
warning, but the number is wrong. Can clear definitions and automatic checks
reduce them?

## Result

![Correct answers of four harness versions in both exams](images/results.png)

Four versions of the harness, the same model (Qwen3.5-9B), 20 questions per exam,
one run per question.

| Version | Practice exam: correct | Final exam: correct | Final exam: silent errors |
|---|---|---|---|
| basic | 8 | 10 | 10 |
| + definitions | 15 | 9 | 11 |
| + checks | 13 | 12 | 8 |
| + both | 16 | 12 | 8 |

I used the practice exam to find mistakes and to design the checks. The final exam
has 20 new questions, and I did not change the harness after it.

**On the practice exam, the full harness doubled the score (8 to 16). On new
questions, the gain was only 2 of 20 (10 to 12), which could be luck.** Without the
second exam, I would have reported a result that was far too good.

## What I learned

- **A reminder at the right moment can work better than an instruction at the
  start.** With both parts, the model answered 3 of 3 questions about months
  correctly, and 0 of 3 with the definitions alone. It had the rule in its
  instructions, but only followed it after a check gave a warning.
- **Definitions can also do harm.** The model sometimes used the revenue
  definition in questions that were not about revenue.
- **Checks can block a correct answer.** In the practice exam, a warning that
  kept repeating stopped the model from answering. Now each type of check warns
  at most twice per question.
- **New questions bring new mistakes.** In the final exam the model filtered one
  table with rows from another table in a different order, and joined on columns
  that never match. No check looked for that.

## How it works

```mermaid
flowchart LR
    Q[Question] --> M[Qwen writes code]
    M --> S[Sandbox runs the code]
    S --> C[Checks look for silent errors]
    C -->|result + warnings| M
    M --> A[Answer]
```

The model gets at most 8 steps. The four versions differ in only two parts:

**Definitions** are three sentences in the instructions, for example: "Revenue is
the sum of item prices in orders with status 'delivered'."

**Checks** watch the pandas joins and groupings while the model's code runs:

| Check | Warns when |
|---|---|
| Double counting | a join repeats rows on both sides |
| Lost rows | a join drops rows, although nothing was filtered |
| Incomplete months | a calculation per month includes nearly empty months |

A check only adds a note to the result. The model decides what to do with it. This
is a real example from the practice exam:

```
total_freight    125608.3

CHECK - Double counting: in a join on 'order_id', 275 keys have several rows in
BOTH tables, so their rows were multiplied. [...]
```

After the second warning, the model rewrote its code and found the correct value,
79644.9.

## Code map

```
Olist-Analyst-Harness/
├── harness/
│   ├── data.py                    # loads the tables, lists and tests the links between them
│   ├── definitions.py             # what "revenue", "customer" and "month" mean here
│   ├── prompt.py                  # the instructions and table descriptions for the model
│   ├── model.py                   # loads Qwen and sends it messages
│   ├── checks.py                  # warns about double counting, lost rows and incomplete months
│   ├── sandbox.py                 # runs the model's code in a separate process
│   └── agent.py                   # the loop: ask the model, run its code, show the result
├── exam/
│   ├── questions.py               # practice exam: 20 questions, answers and typical mistakes
│   ├── final_questions.py         # final exam: 20 new questions, used only once
│   ├── run_exam.py                # lets one harness version take an exam, saves the logs
│   ├── grading.py                 # grades answers: correct, trap, wrong or no answer
│   ├── compare.py                 # compares the results of several versions
│   └── make_chart.py              # grades both exams and draws the chart above
├── notebooks/
│   ├── 01_know_the_data.ipynb     # step 1: the tables, their links and the traps in them
│   ├── 02_the_exam.ipynb          # step 2: the questions, the answers and the grader
│   ├── 03_basic_harness.ipynb     # step 3: Qwen takes the exam (needs a GPU)
│   ├── 04_definitions_and_checks.ipynb  # steps 4 and 5: four versions compared (needs a GPU)
│   └── 05_final_exam.ipynb        # step 6: new questions, the fair test (needs a GPU)
├── tests/
│   ├── test_data.py               # tests data.py on tiny made-up tables
│   ├── test_grading.py            # tests the grader and both exams
│   ├── test_checks.py             # tests the three checks and the definitions
│   └── test_agent.py              # tests the loop and the sandbox with a pretend model
├── results/                       # practice exam: every conversation, one file per version
│   └── final/                     # final exam: the same
├── images/
│   └── results.png                # the chart above
├── data/                          # put the CSV files here (not uploaded to GitHub)
├── requirements.txt               # Python packages
└── LICENSE                        # MIT licence for the code
```

## Run it

```
git clone https://github.com/Hossein-1991/Olist-Analyst-Harness
cd Olist-Analyst-Harness
pip install -r requirements.txt
python -m pytest                   # no GPU and no download needed
python -m exam.make_chart          # grades the saved results again, no GPU needed
jupyter notebook
```

The code uses the CSV files in `data/` if they are there, and otherwise downloads
them from Kaggle. Notebooks 03, 04 and 05 run Qwen3.5-9B and need a GPU with about
24 GB of memory, such as the L4 in Google Colab. They load the saved answers from `results/`; delete those files
if you want the model to answer again.

**Safety:** the sandbox protects against crashes and endless loops, not against
attacks. Run the agent in Colab or Docker, not directly on your own computer.

## Limits

- 20 questions per exam is small: one question is 5 percentage points.
- One model, one dataset and one run per question.
- Both exams were written for this project and cover the same five types of traps.
- The double-counting check never gave a warning in the final exam, so its value on
  new questions is unknown.
- The sentence "always follow them" above the definitions may be one reason why the
  model used them too often. I did not test another wording.

## Ideas for later

- New checks for the mistakes in the final exam: a join without any match, and a
  filter that uses rows from another table. They would need a third set of questions.
- Several runs per question and other models, to separate real effects from luck.
- An outside benchmark such as [DABstep](https://huggingface.co/spaces/adyen/DABstep).

## Licence and data

The code has an MIT licence.


[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
licence CC BY-NC-SA 4.0 (non-commercial). The data is not included in this repo. An
older version of the dataset has 100,000 reviews instead of 99,224, which slightly
changes the answers to the review questions.
