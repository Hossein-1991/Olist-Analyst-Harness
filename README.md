# Olist Analyst Harness

> **This branch contains version 2, which is still being tested.** The results below
> are from version 1. See notebooks 06 and 07.

**Can an AI analyst be trusted with business data, and can simple code around it
make it more reliable?**

In this project, a language model (Qwen3.5-9B) answers questions about a real online
shop, such as *"What was our revenue in March 2018?"*. It writes Python code, my
program runs the code, and the model reads the result and answers.

The model often gives answers that look fine but are wrong. I built two ways to
reduce these mistakes and measured whether they work.

**The short answer:** on the questions I used while building, the score doubled from
8 to 16 out of 20. On 20 new questions, it only rose from 10 to 12.

**Contents:** [The problem](#1-the-problem-wrong-answers-that-look-right) ·
[What the harness does](#2-what-the-harness-does) ·
[The two improvements](#3-the-two-improvements) ·
[The test](#4-how-i-tested-it) ·
[Results](#5-results) ·
[What I learned](#6-what-i-learned) ·
[Limits](#7-limits) ·
[Code](#8-the-code) ·
[Run it](#9-run-it-yourself)

## 1. The problem: wrong answers that look right

When code crashes, you see an error and fix it. The dangerous case is code that runs
without any error and prints a wrong number. I call this a **silent error**.

Here is a small example. One order has 3 items and was paid in 2 parts, 40 by card
and 20 by voucher, so the customer paid **60**. To analyse the order, you join the
items table with the payments table:

| Item | Payment | Paid |
|---|---|---|
| pen | card | 40 |
| pen | voucher | 20 |
| book | card | 40 |
| book | voucher | 20 |
| bag | card | 40 |
| bag | voucher | 20 |

Every item is paired with every payment. If you now add up the "Paid" column, you
get **180** instead of 60. There is no warning.

The same mistake on the real data, for March 2018, gives 1,475,600 instead of
1,159,652: 27% too much.

### The data and its traps

The data comes from Olist, an online marketplace in Brazil. It has about 100,000
orders from 2016 to 2018, in several connected tables (orders, items, payments,
reviews, customers, products, sellers).

I looked for places where normal-looking code gives a wrong number, and found four
types of traps:

| Trap | Example from the data |
|---|---|
| **Double counting** | Joining items with payments repeats the payments, as shown above |
| **Unclear words** | `customer_id` is different for every order. If you use it to count customers who came back, you get 0. The correct number is 2,997 |
| **Incomplete months** | September 2018 has only 16 orders because the data ends there. It looks as if sales collapsed |
| **Lost rows** | 775 orders have no items. They disappear when you join the two tables, which changes averages and percentages |

## 2. What the harness does

The model has never seen the shop's data, and it cannot open files or run code. The
harness stands between the model and the data. Its job is to take a business question,
let the model work on it, and return an answer.

### The questions

These are typical questions that a manager might ask. Some are ordinary, and some
contain one of the traps from section 1:

| Type | Example question |
|---|---|
| Ordinary | How many orders were placed in 2017? |
| Double counting | What is the total freight value of all orders that were paid at least partly with a voucher? |
| Unclear words | How many customers have placed more than one order? |
| Incomplete months | In which month was our revenue lowest? |
| Lost rows | What is the average number of items per order, over all canceled orders? |

The model sees only the question. It is not told that there is a trap.

### From question to answer

```mermaid
flowchart LR
    Q[Question] --> M[Model writes code]
    M --> S[Harness runs the code]
    S -->|result or error| M
    M --> A[Answer]
```

This is what happened with the voucher question:

1. **The harness describes the data.** It sends the model the question, the names of
   all tables and columns, and how the tables are connected.
2. **The model writes Python code** to calculate the freight value.
3. **The harness runs the code** in a separate process (a sandbox), so broken code
   cannot stop the whole program.
4. **The code fails.** The harness sends the error message back, and the model repairs
   its code.
5. **The new code works** and prints 125,608.30. The model gives this as its answer.

The harness allows at most 8 rounds per question and saves the whole conversation.

The harness did its job here: it helped the model repair a crash. But the answer is
**wrong**. The correct value is 79,644.90. The model joined items with payments and
counted some freight values several times. Nothing crashed, so nobody noticed.

This simple version is called the **basic harness**. The next section shows how I
tried to catch such mistakes.

## 3. The two improvements

### Definitions: tell the model what words mean

"Revenue" can mean everything customers paid, or only the prices of delivered
products. Both can be calculated correctly, so the model has to be told which one I
mean. I added three short rules to its instructions:

- **Revenue** is the sum of item prices in delivered orders, without freight.
- **A customer** is identified by `customer_unique_id`, not by `customer_id`.
- **Months:** only January 2017 to August 2018 are complete. Use only these months
  for comparisons and monthly averages.

### Checks: look for suspicious steps while the code runs

A wrong number does not look wrong. But the *steps* that lead to it often leave
traces. For example, after a bad join there are more rows than there should be.

A check is a small Python function that looks for such a trace. It runs automatically
each time the model's code joins or groups tables. If it finds something suspicious,
the harness writes a warning below the result.

```mermaid
flowchart LR
    M[Model writes code] --> S[Harness runs the code]
    S --> C{Is a step suspicious?}
    C -->|no| R[Result]
    C -->|yes| W[Result + warning]
    R --> M
    W --> M
```

There are three checks:

| Check | What it looks at | When it warns |
|---|---|---|
| **Double counting** | Every join of two tables | The same order has several rows in *both* tables, so its rows are multiplied |
| **Lost rows** | Every join of two tables | Some rows have no partner in the other table and disappear |
| **Incomplete months** | Every calculation per month | It includes months with almost no orders, such as September 2018 |

**The voucher question again, now with checks.** The model wrote the same wrong code,
but this time it saw more than the number:

```
total_freight    125608.3

CHECK - Double counting: in a join on 'order_id', 275 keys have several rows
in BOTH tables, so their rows were multiplied. Sums and averages over the
result can be wrong.
```

In plain words: 275 orders have several items *and* several payments, so their freight
was counted more than once. At first the model changed its code but kept the same
mistake. After a second warning it understood the problem, stopped joining the two
tables, and found the correct value: **79,644.90**.

**What a check cannot do:**

- It does not know the correct answer. It only says that a step looks risky.
- It does not change the code. The model decides whether the warning matters.
- It can be wrong. Sometimes losing rows is harmless, and then the model should ignore
  the warning.

### Why both are needed

| | Definitions | Checks |
|---|---|---|
| **When** | Before the model starts | While its code is running |
| **Prevents or finds** | A wrong *meaning* | A wrong *calculation* |
| **Example** | Counting `customer_id` instead of real customers | Counting the same payment three times |

## 4. How I tested it

**Four versions.** To see what each improvement does, I tested the same model with
four versions of the harness:

| Version | Definitions | Checks |
|---|---|---|
| Basic | no | no |
| + definitions | yes | no |
| + checks | no | yes |
| + both | yes | yes |

**Questions with known answers.** I used 20 business questions per exam. Six are
ordinary, and 14 contain one of the traps. The correct answers were
calculated in Python and compared with a second calculation in SQL.

**Two exams.** This is the most important part of the test:

- The **practice exam** was used to find the model's mistakes and to design the
  checks. A good score here proves little, because the harness was built around these
  questions.
- The **final exam** has 20 new questions. I ran it once and did not change the
  harness afterwards. This is the fair test.

In machine learning, these are called the development set and the test set.

## 5. Results

![Correct answers of the four versions in both exams](images/results.png)

| Version | Practice exam: correct | Final exam: correct | Final exam: silent errors |
|---|---|---|---|
| Basic | 8 of 20 | 10 of 20 | 10 |
| + definitions | 15 of 20 | 9 of 20 | 11 |
| + checks | 13 of 20 | **12 of 20** | **8** |
| + both | 16 of 20 | **12 of 20** | **8** |

**How to read this:** in the practice exam (blue), both improvements seem to help a
lot. In the final exam (orange), most of that gain is gone. The versions with checks
are still the best, but only by 2 questions, which could be luck.

Without the final exam, I would have reported that my harness doubles the score. That
would have been wrong.

## 6. What I learned

**A warning at the right moment can work better than a rule at the start.** The final
exam has three questions about months. With the definitions alone, the model got none
of them right, although the rule about complete months was in its instructions. When
a check also warned about incomplete months, it got all three right.

**Definitions can also cause mistakes.** The model sometimes used the revenue rule
where it did not belong. One question asked for the average price of *all* orders, and
the model counted only the delivered ones.

**Too many warnings are harmful.** In the practice exam, the model once had the
correct answer, but the same warning came back every time. It kept changing its code
until it ran out of steps. Now each type of check warns at most twice per question.

**The model finds new ways to be wrong.** In the final exam, it tried to select
customers from one state by comparing two tables row by row, although the rows are in
a different order. Only 12% of the selected orders were really from that state, but
the revenue looked normal. None of my checks looks for this.

## 7. Limits

- Each exam has only 20 questions, so one question is worth 5 percentage points.
- I tested one model on one dataset, with one run per question.
- Both exams were written for this project and contain the same four types of traps.
  The results say nothing about other kinds of mistakes.
- The double-counting check never gave a warning in the final exam, so I do not know
  whether it helps on new questions.

**Ideas for later:** checks for the new mistakes (tested on a third set of questions),
several runs per question, other models, and an outside benchmark such as
[DABstep](https://huggingface.co/spaces/adyen/DABstep).

## 8. The code

The notebooks explain the project step by step, so they are the best place to start.
Notebooks 03 to 05 show the real conversations with the model.

```
Olist-Analyst-Harness/
├── harness/
│   ├── data.py                    # loads the tables, lists and tests the links between them
│   ├── definitions.py             # what "revenue", "customer" and "month" mean here
│   ├── prompt.py                  # the instructions and table descriptions for the model
│   ├── model.py                   # loads Qwen and sends it messages
│   ├── more_checks.py             # version 2: three more checks
│   ├── versions.py                # the four settings compared for version 2
│   ├── checks.py                  # warns about double counting, lost rows and incomplete months
│   ├── sandbox.py                 # runs the model's code in a separate process
│   └── agent.py                   # the loop: ask the model, run its code, show the result
├── exam/
│   ├── questions.py               # practice exam: 20 questions, answers and typical mistakes
│   ├── final_questions.py         # final exam: 20 new questions, used only once
│   ├── second_final_questions.py  # second final exam: 40 new questions for version 2
│   ├── run_exam.py                # lets one harness version take an exam, saves the logs
│   ├── grading.py                 # grades answers: correct, trap, wrong or no answer
│   ├── compare.py                 # compares the results of several versions
│   └── make_chart.py              # grades both exams and draws the chart
├── notebooks/
│   ├── 01_know_the_data.ipynb     # step 1: the tables, their links and the traps in them
│   ├── 02_the_exam.ipynb          # step 2: the questions, the answers and the grader
│   ├── 03_basic_harness.ipynb     # step 3: Qwen takes the exam (needs a GPU)
│   ├── 04_definitions_and_checks.ipynb  # steps 4 and 5: four versions compared (needs a GPU)
│   ├── 05_final_exam.ipynb        # step 6: new questions, the fair test (needs a GPU)
│   ├── 06_version_2.ipynb         # step 7: version 2 on all 40 old questions (needs a GPU)
│   └── 07_second_final_exam.ipynb # step 8: 40 new questions, three runs per version (needs a GPU)
├── tests/
│   ├── test_data.py               # tests data.py on tiny made-up tables
│   ├── test_grading.py            # tests the grader and both exams
│   ├── test_checks.py             # tests the three checks and the definitions
│   ├── test_agent.py              # tests the loop and the sandbox with a pretend model
│   └── test_version_2.py          # tests the parts added in version 2
├── results/                       # practice exam: every conversation, one file per version
│   ├── final/                     # final exam: the same
│   ├── version_2_practice/        # version 2: the 40 old questions, one file per setting
│   └── second_final/              # second final exam: nine files, three runs of three versions
├── images/
│   └── results.png                # the results chart
├── data/                          # put the CSV files here (not uploaded to GitHub)
├── requirements.txt               # Python packages
└── LICENSE                        # MIT licence for the code
```

## 9. Run it yourself

```
git clone https://github.com/Hossein-1991/Olist-Analyst-Harness
cd Olist-Analyst-Harness
pip install -r requirements.txt
```

**Without a GPU** you can run the tests, grade the saved answers again and draw the
chart, and use notebooks 01 and 02:

```
python -m pytest
python -m exam.make_chart
jupyter notebook
```

**With a GPU** you can also let the model answer questions, in notebooks 03 to 05. It
needs about 24 GB of GPU memory, such as the L4 in Google Colab. These notebooks load
the saved answers from `results/`. Delete those files if you want the model to answer
again.

The data is downloaded from Kaggle automatically, unless the CSV files are already in
`data/`.

**Safety:** the sandbox protects against crashes and endless loops, not against
attacks. Run the model's code in Colab or Docker, not directly on your own computer.

## Licence and data

The code has an MIT licence. The data is the
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
licence CC BY-NC-SA 4.0 (non-commercial). It is not included in this repo. The results
use the version with 99,224 reviews. An older version has 100,000, which slightly
changes the answers to the review questions.
