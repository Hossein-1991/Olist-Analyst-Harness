# Olist Analyst Harness

**Can simple code around an AI model make it a more reliable data analyst?**

In this project, a language model (Qwen3.5-9B) answers questions about a real online
shop, such as *"What was our revenue in March 2018?"*. It writes Python code, my
program runs the code, and the model reads the result and answers.

The model often gives answers that look fine but are wrong. I built a program around
it that prevents or catches some of these mistakes, and I measured how well it works.

**The short answer:** yes, but it took two attempts.

- **Version 1** looked great on the questions I used while building it. On new
  questions, most of the improvement was gone.
- **Version 2** was built after I studied those mistakes. On 40 new questions, it
  answered **89%** correctly, compared with **74%** for version 1. The number of wrong
  answers fell by more than half.

About 1 in 9 answers is still wrong, so a person should check important results.

**Contents:** [The problem](#1-the-problem-wrong-answers-that-look-right) ·
[What the harness does](#2-what-the-harness-does) ·
[Version 1](#3-version-1-definitions-and-checks) ·
[The first test](#4-the-first-test-a-disappointment) ·
[Version 2](#5-version-2-learning-from-the-mistakes) ·
[The second test](#6-the-second-test-a-real-improvement) ·
[What I learned](#7-what-i-learned) ·
[Limits](#8-limits) ·
[Code](#9-the-code) ·
[Run it](#10-run-it-yourself)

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
tried to prevent such mistakes.

## 3. Version 1: definitions and checks

### Definitions: tell the model what words mean

"Revenue" can mean everything customers paid, or only the prices of delivered
products. Both can be calculated correctly, so the model has to be told which one I
mean. I added three short rules to its instructions, with the note "always follow them":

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

## 4. The first test: a disappointment

### How the test works

**Questions with known answers.** I wrote exams with business questions. Some are
ordinary, and most contain one of the traps. The correct answers were calculated in
Python and compared with a second calculation in SQL.

**Two exams with 20 questions each.** This is the most important part of the test:

- The **practice exam** was used to find the model's mistakes and to design the
  checks. A good score here proves little, because the harness was built around these
  questions.
- The **final exam** has new questions. I ran it once and did not change version 1
  afterwards. This is the fair test.

In machine learning, these are called the development set and the test set.

**Four settings.** To see what each part does, the same model took both exams with the
basic harness, with definitions only, with checks only, and with both. The last one is
**version 1**.

### Result

![Correct answers of the four settings in both exams](images/first_experiment.png)

| Setting | Practice exam: correct | Final exam: correct |
|---|---|---|
| Basic harness | 8 of 20 | 10 of 20 |
| + definitions | 15 of 20 | 9 of 20 |
| + checks | 13 of 20 | 12 of 20 |
| + both (version 1) | 16 of 20 | 12 of 20 |

**How to read this:** on the practice questions (blue), version 1 doubles the score. On
new questions (orange), it is only 2 answers better than the basic harness, and that
could be luck.

Without the final exam, I would have reported that my harness doubles the score. That
would have been wrong.

## 5. Version 2: learning from the mistakes

I read every wrong answer in the final exam, looked for the cause, and changed the
harness:

| What went wrong | What I changed |
|---|---|
| The model used the revenue rule in questions that were not about revenue | The instructions now say: use a definition **only if the question uses that word** |
| It used item prices when the question asked for the amount *paid* | A **new definition** for "amount paid" |
| It knew the rule about customers, but still counted `customer_id` | A **clearer definition** that says how to get the right column |
| It joined product IDs with category names. Nothing matched, and it answered 0 | **New check:** a join finds no matches at all |
| It filtered one table with rows from another table, which are in a different order | **New check:** a filter uses another table |
| It grouped by a column where every group has only one row | **New check:** a grouping that changes nothing |
| It gave an answer without comparing it with the question again | A **final review**: the model must check its last code once more before the answer counts |

I also tested the model's **thinking mode**, in which it reasons before each reply, and
fixed a small problem: the model now gets a message when it has only one reply left.

This is how version 2 works:

```mermaid
flowchart LR
    Q[Question + definitions] --> M[Model writes code]
    M --> S[Harness runs the code]
    S --> C[Six checks]
    C -->|result, maybe a warning| M
    M --> A[First answer]
    A --> R[Final review]
    R -->|corrected code| S
    R --> F[Final answer]
```

## 6. The second test: a real improvement

I had already read the mistakes in both old exams, so they could not be used as a fair
test anymore. They became practice questions, and I needed a new final exam. This time
I made the test stricter:

- **40 new questions.** They were written without using any result of version 2, and
  [published](https://github.com/Hossein-1991/Olist-Analyst-Harness/commit/faa71a9)
  before the test. For six of them, I did not think about traps at all, only about what
  a shop manager would want to know.
- **Three runs for every version,** because the model does not always give the same
  answer. Version 1 once got 12 of 20 questions right, and 15 of the same 20 in another
  run.
- **The comparison was fixed before the test:** version 1 against version 2 with thinking.

### Result

![Correct answers of version 1 and version 2 on 40 new questions](images/second_experiment.png)

| Version | Run 1 | Run 2 | Run 3 | Average | Silent errors in all runs | Time per exam |
|---|---|---|---|---|---|---|
| Version 1 | 27 | 32 | 30 | 29.7 of 40 | 29 of 120 | 12 min |
| Version 2 without thinking | 34 | 36 | 35 | 35.0 of 40 | 14 of 120 | 17 min |
| **Version 2 with thinking** | 37 | 35 | 35 | **35.7 of 40** | **13 of 120** | 41 min |

**How sure is this?** Version 2 with thinking answers 6 more questions correctly than
version 1. The 95% interval goes from 2.3 to 10 questions. It does not contain 0, so
luck alone is an unlikely explanation. Even the worst run of version 2 is better than
the best run of version 1.

Version 2 was better in every group of questions:

| Type of question | Version 1 | Version 2 with thinking |
|---|---|---|
| Ordinary | 83% | 89% |
| Unclear words | 62% | 92% |
| Double counting | 83% | 97% |
| Incomplete months | 67% | 78% |
| Lost rows | 58% | 83% |

**An example:** "How many orders has our most frequent customer placed?" Version 1
answered 1 in two of three runs, because it counted `customer_id`. Version 2 found the
correct answer, 17, every time.

## 7. What I learned

**Test on new questions.** Version 1 looked twice as good as the basic harness until I
gave it questions it had not been built for.

**One run is not enough.** The same version can get 27 questions right in one run and
32 in the next. Small differences between single runs mean nothing.

**How you write a rule matters.** In version 1, "always follow them" made the model use
the revenue rule in the wrong places. Version 2 says when a rule applies, and questions
with unclear words improved the most.

**Asking the model to review its code can help.** Without thinking, the review
corrected 6 answers and spoiled 1. With thinking, it corrected 2.

**Thinking longer was not worth it.** It added less than one correct answer and took more
than twice as long. I would use version 2 without thinking.

**Too many warnings are harmful.** Once, the model already had the correct answer, but
the same warning came back every time. It kept changing its code until it had no replies
left. Now each type of check warns at most twice per question.

**Some mistakes are stubborn.** One question asks for the reviews of late orders. The
promised delivery date is stored as midnight, so a parcel that arrives at 14:00 on the
promised day looks late. Version 2 with thinking made this mistake in all three runs.

## 8. Limits

- I tested one model on one dataset.
- All exams were written for this project and contain the same four types of traps. The
  results say nothing about other kinds of mistakes.
- Version 2 contains several changes, and I did not test each one alone. The three new
  checks gave a warning only 3 times in the second final exam, so most of the gain
  probably comes from the better definitions and the final review.
- I did not run the basic harness on the 40 new questions, so I do not know the full
  distance from the basic harness to version 2.

**Ideas for later:** test every change alone, other models, and an outside benchmark
such as [DABstep](https://huggingface.co/spaces/adyen/DABstep).

## 9. The code

The notebooks explain the project step by step, so they are the best place to start.
Notebooks 03 to 07 show real results and conversations with the model.

```
Olist-Analyst-Harness/
├── harness/
│   ├── data.py                    # loads the tables, lists and tests the links between them
│   ├── definitions.py             # what "revenue", "customer" and "month" mean here
│   ├── prompt.py                  # the instructions and table descriptions for the model
│   ├── model.py                   # loads Qwen and sends it messages
│   ├── checks.py                  # version 1: warns about double counting, lost rows and incomplete months
│   ├── more_checks.py             # version 2: three more checks
│   ├── versions.py                # the settings of version 1 and version 2, with and without thinking
│   ├── sandbox.py                 # runs the model's code in a separate process
│   └── agent.py                   # the loop: ask the model, run its code, show the result, ask for a review
├── exam/
│   ├── questions.py               # practice exam: 20 questions, answers and typical mistakes
│   ├── final_questions.py         # first final exam: 20 new questions for version 1
│   ├── second_final_questions.py  # second final exam: 40 new questions for version 2
│   ├── run_exam.py                # lets one harness version take an exam, saves the logs
│   ├── grading.py                 # grades answers: correct, trap, wrong or no answer
│   ├── compare.py                 # compares versions, also over several runs
│   └── make_chart.py              # grades all saved answers and draws the two charts
├── notebooks/
│   ├── 01_know_the_data.ipynb     # step 1: the tables, their links and the traps in them
│   ├── 02_the_exam.ipynb          # step 2: the questions, the answers and the grader
│   ├── 03_basic_harness.ipynb     # step 3: Qwen takes the exam (needs a GPU)
│   ├── 04_definitions_and_checks.ipynb  # steps 4 and 5: four versions compared (needs a GPU)
│   ├── 05_final_exam.ipynb        # step 6: the first final exam (needs a GPU)
│   ├── 06_version_2.ipynb         # step 7: version 2 on all 40 old questions (needs a GPU)
│   └── 07_second_final_exam.ipynb # step 8: the second final exam (needs a GPU)
├── tests/
│   ├── test_data.py               # tests data.py on tiny made-up tables
│   ├── test_grading.py            # tests the grader and the exams
│   ├── test_checks.py             # tests the three checks and the definitions
│   ├── test_agent.py              # tests the loop and the sandbox with a pretend model
│   └── test_version_2.py          # tests the parts added in version 2
├── results/                       # practice exam: every conversation, one file per version
│   ├── final/                     # first final exam: the same
│   ├── version_2_practice/        # version 2: the 40 old questions, one file per setting
│   └── second_final/              # second final exam: nine files, three runs of three versions
├── images/
│   ├── first_experiment.png       # the chart for version 1
│   └── second_experiment.png      # the chart for version 2
├── data/                          # put the CSV files here (not uploaded to GitHub)
├── requirements.txt               # Python packages
└── LICENSE                        # MIT licence for the code
```

## 10. Run it yourself

```
git clone https://github.com/Hossein-1991/Olist-Analyst-Harness
cd Olist-Analyst-Harness
pip install -r requirements.txt
```

**Without a GPU** you can run the tests, grade all saved answers again and draw the
charts, and use notebooks 01 and 02:

```
python -m pytest
python -m exam.make_chart
jupyter notebook
```

**With a GPU** you can also let the model answer questions, in notebooks 03 to 07. It
needs about 24 GB of GPU memory, such as the L4 in Google Colab. The notebooks can load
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
