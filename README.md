# Olist Analyst Harness

**Can simple code around an AI model make it a more reliable data analyst?**

In this project, a language model (Qwen3.5-9B) answers questions about a real online
shop, such as *"What was our revenue in March 2018?"*. It writes Python code, my
program runs the code, and the model reads the result and answers.

The model often gives answers that look fine but are wrong. I built a program around
it that prevents or catches some of these mistakes, and I measured how well it works.

**The short answer:** yes. This is the result on 40 new questions, with the same model in
all three rows:

| The program around the model | Correct answers |
|---|---|
| **Basic harness:** only runs the model's code | 51% |
| **Version 1:** also explains the shop's words and warns about risky steps | 74% |
| **Version 2:** improved after studying the mistakes of version 1 | **89%** |

It took two attempts. In a first, smaller test with new questions, version 1 was hardly
better than the basic harness. That is why I built version 2 and a larger test.

About 1 in 9 answers is still wrong, so a person should check important results.

All experiments ran on **one NVIDIA L4 GPU with 24 GB of memory** in Google Colab, the
largest GPU I could use. The questions, all answers and the exact settings are in this
repo, so the results can serve as a [baseline](#9-setup-and-baseline) for further
research.

### The project in 9 steps

| Step | What I did | What came out | Notebook |
|---|---|---|---|
| 1 | Studied the data and looked for places where normal code gives a wrong number | Four types of traps | [01](notebooks/01_know_the_data.ipynb) |
| 2 | Wrote an exam of 20 business questions with verified answers | A way to measure how good the model is | [02](notebooks/02_the_exam.ipynb) |
| 3 | Built the basic harness and let the model take the exam | 8 of 20 correct, 12 wrong without any warning | [03](notebooks/03_basic_harness.ipynb) |
| 4, 5 | Added definitions and checks: **version 1** | 16 of 20 correct on the same questions | [04](notebooks/04_definitions_and_checks.ipynb) |
| 6 | Tested version 1 on 20 new questions | Only 12 of 20 correct | [05](notebooks/05_final_exam.ipynb) |
| 7 | Studied the mistakes and built **version 2** | 36 of the 40 old questions correct | [06](notebooks/06_version_2.ipynb) |
| 8 | Tested both versions on 40 new questions, three times each | Version 1: 74%, version 2: **89%** | [07](notebooks/07_second_final_exam.ipynb) |
| 9 | Gave the same 40 questions to the basic harness, to see how much all parts help together | Basic harness: 51% | [08](notebooks/08_basic_on_new_questions.ipynb) |

**Contents:** [1 The problem](#1-the-problem-wrong-answers-that-look-right) ·
[2 What the harness does](#2-what-the-harness-does) ·
[3 Version 1](#3-version-1-definitions-and-checks) ·
[4 The first test](#4-the-first-test-a-disappointment) ·
[5 Version 2](#5-version-2-learning-from-the-mistakes) ·
[6 The second test](#6-the-second-test-a-real-improvement) ·
[7 What I learned](#7-what-i-learned) ·
[8 Limits](#8-limits) ·
[9 Setup and baseline](#9-setup-and-baseline) ·
[10 The code](#10-the-code) ·
[11 Run it](#11-run-it-yourself) ·
[12 Small dictionary](#12-small-dictionary)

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
| **Unclear words** | A name does not mean what you expect. `customer_id` sounds like one number per person, but it is a new number for every order (see below) |
| **Incomplete months** | September 2018 has only 16 orders because the data ends there. It looks as if sales collapsed |
| **Lost rows** | 775 orders have no items. They disappear when you join the two tables, which changes averages and percentages |

**More about `customer_id`.** These are three real orders from the same person:

| Order date | `customer_id` | `customer_unique_id` |
|---|---|---|
| 5 September 2017 | 0bf8bf19... | 8d50f5ea... |
| 21 May 2018 | a8fabc80... | 8d50f5ea... |
| 7 August 2018 | 897b7f72... | 8d50f5ea... |

The `customer_id` is different every time, so this person looks like three different
customers. Only `customer_unique_id` stays the same. If you count customers who came back
with `customer_id`, you get **0**. With `customer_unique_id`, you get the correct number,
**2,997**.

## 2. What the harness does

A language model can only read text and write text. It can *write* Python code, but it
cannot *run* it, and it cannot open the shop's files. Alone, it could only guess our
revenue.

The harness stands between the model and the data. It takes a business question, lets the
model work on it, and returns an answer.

**What does the model see of the data?** It never gets the complete tables. They are too
big: the orders table alone has 99,441 rows. It sees only:

- **a description:** the names of the tables and columns, the number of rows, and one
  example value per column
- **the output of its own code:** for example one number, or the first five rows of a
  table (at most 3,000 characters)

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

### The basic harness and the versions built on it

What you have just seen is the **basic harness**. It does only what the model needs to
work with the data at all. It does nothing to prevent wrong answers.

The definitions, the checks and the final review in the next sections are **extra parts**,
added to the basic harness one after the other:

| What the harness does | No harness | Basic | Version 1 | Version 2 |
|---|---|---|---|---|
| Describes the tables | no | yes | yes | yes |
| Runs the code and sends back the result or the error | no | yes | yes | yes |
| Stops after 8 replies and saves the conversation | no | yes | yes | yes |
| Explains what the shop's words mean (definitions) | no | no | yes | improved |
| Warns about suspicious steps (checks) | no | no | 3 checks | 6 checks |
| Asks the model to review its answer | no | no | no | yes |

The basic harness is also my **starting point for the comparison**. Only with its score
can I say how much the extra parts help.

## 3. Version 1: definitions and checks

### Definitions: tell the model what words mean

Take the question "What was our revenue?" and a shop with only two orders:

| Order | Product price | Delivery fee | Customer paid | Status |
|---|---|---|---|---|
| A | 50 | 10 | 60 | delivered |
| B | 30 | 5 | 35 | canceled |

- If revenue means **everything customers paid**, the answer is 60 + 35 = **95**.
- If revenue means **the prices of delivered products**, the answer is **50**. The
  delivery fees and the canceled order do not count.

In the real data, March 2018 gives 1,159,652 with the first meaning and 953,356 with the
second. Neither number is a calculation mistake. They answer two different questions, and
the model cannot know which one the shop means. A company has to decide this. In this
project, revenue has the second meaning.

I added three short rules to the model's instructions, with the note "always follow them":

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

**Grading.** Every answer gets one of four results. The program does this automatically
by comparing the answer with the correct value:

| Result | Meaning |
|---|---|
| Correct | The right answer (small rounding differences are allowed) |
| Trap | Exactly the wrong number that the typical mistake gives |
| Wrong | Any other wrong answer |
| No answer | The model did not give an answer |

"Trap" and "wrong" together are the **silent errors**: the model gives an answer, and
nothing shows that it is false.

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

I read every wrong answer that version 1 gave in the final exam, looked for the cause,
and changed the harness in five ways.

### Change 1: better definitions

| What went wrong | What I changed |
|---|---|
| The model used the revenue rule in questions that were not about revenue | Instead of "always follow them", the instructions now say: use a definition **only if the question uses that word** |
| The question asked for the amount *paid*, but the model added up item prices | A **new definition**: the amount paid is the sum of the payments, and it is not the same as revenue |
| The model knew the rule about customers, but still counted `customer_id` | A **clearer definition**: never count or group by `customer_id`, and how to get the right column |

### Change 2: three new checks

| Check | Example of the mistake | What the warning says |
|---|---|---|
| **No matches** | The model joined product IDs with category names. No row matched, and it answered 0 | These two columns do not contain the same kind of data |
| **Row order** | The model filtered the orders table by the state in the customers table. But row 5 of one table is not the same customer as row 5 of the other. Only 12% of the selected orders were really from that state | The rows of these tables are not in the same order. Join them first |
| **Useless group** | The model grouped the orders by `customer_id` to get the average number of orders per customer. Every group has exactly one order, so the average is always 1 | Every group has only one row. Is this the right column? |

Together with the three checks of version 1, there are now six.

### Change 3: a final review

When the model gives an answer, the harness does not accept it immediately. It repeats
the question and asks the model to check its last code:

1. Does the code use the table and column that the question asks about?
2. If the question uses a word from the definitions, does the code follow the definition?
3. Does the code use a filter or a definition that the question did not ask for?
4. Were the tables joined on columns that belong together?

The model can then send corrected code or confirm its answer. This happens once per
question.

**A real example:** "How many orders were paid with more than one payment type?" The
model first answered 2,961. That is the number of orders with more than one *payment*,
and two payments by credit card are still only one *type*. After the review, it noticed
the difference and corrected its answer to **2,246**, which is right.

### Change 4: a message before the last reply

The model has at most 8 replies per question. In one practice question it had already
found the right numbers, but had no reply left to give the answer. Now the harness tells
it when only one reply is left.

### Change 5: thinking mode

Qwen can "think" before it replies: it writes down its reasoning first, and only then
the code or the answer. This takes more time, so I tested version 2 with and without it.

### All parts together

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

### First look: the old questions

I had now read the mistakes in both exams, so their 40 questions became practice
questions:

| Setting | Correct |
|---|---|
| Version 1 | 31 of 40 |
| Version 1 with thinking | 32 of 40 |
| Version 2 without thinking | 36 of 40 |
| Version 2 with thinking | 36 of 40 |

This looked promising. But version 1 had looked promising too, so I did not trust this
result and prepared a new test.

## 6. The second test: a real improvement

A fair test needs questions that were not used to build the harness. This time I also
made the test stricter:

- **40 new questions.** They were written without using any result of version 2, and
  [published](https://github.com/Hossein-1991/Olist-Analyst-Harness/commit/faa71a9)
  before the test. For six of them, I did not think about traps at all, only about what
  a shop manager would want to know.
- **Three runs for every version.** The model does not always give the same answer.
  Version 1 once got 12 of 20 questions right, and 15 of the same 20 in another run. So
  every version took the whole exam three times.
- **The comparison was fixed before the test:** version 1 against version 2 with thinking.
- **The basic harness was added later,** when the other results were already known. It is
  still the same as in step 3, and nobody used the new questions to change it.

**Which of the three answers counts?** All of them. Every run is a complete exam with its
own score, and the three scores are averaged. For version 2 with thinking, this is
(37 + 35 + 35) / 3 = 35.7. The harness does not pick the best of the three answers. The
runs are only for measuring: a shop manager would ask once and get one answer.

### Result

![Correct answers of the basic harness, version 1 and version 2 on 40 new questions](images/second_experiment.png)

| Version | Run 1 | Run 2 | Run 3 | Average | Silent errors in all runs | Time per exam |
|---|---|---|---|---|---|---|
| Basic harness | 21 | 20 | 20 | 20.3 of 40 | 59 of 120 | 7 min |
| Version 1 | 27 | 32 | 30 | 29.7 of 40 | 29 of 120 | 12 min |
| Version 2 without thinking | 34 | 36 | 35 | 35.0 of 40 | 14 of 120 | 17 min |
| **Version 2 with thinking** | 37 | 35 | 35 | **35.7 of 40** | **13 of 120** | 41 min |

### How sure is this?

Version 2 with thinking answers 6 more questions correctly than version 1. But maybe I
was lucky with my 40 questions, and they happen to suit version 2. With 40 other
questions, the gain could be 3, or 9, or even 0.

I cannot write thousands of new exams, but the computer can imitate them:

1. Write each of the 40 questions on a card, together with how much better version 2 was
   on this question.
2. Put all cards in a bag. Draw one card, note it, and **put it back**. Do this 40 times.
   This gives one imaginary exam. Some questions are in it twice, others not at all.
3. Calculate the gain of version 2 in this imaginary exam.
4. Repeat this 10,000 times.

![The gain of version 2 in 10,000 imaginary exams](images/how_sure.png)

**How to read this:** each bar shows how many imaginary exams had that gain. Most are
around 6. In 95% of them (orange), the gain was between **2.3 and 10 questions**. In only 7
of the 10,000 exams, version 2 was not better. So it is very unlikely that version 2 won
just because of a lucky choice of questions.

This says nothing about completely different kinds of questions, because all cards come
from my own exam. (In statistics, this method is called *bootstrap*, and the orange range
is a *95% confidence interval*.)

There is a second sign: even the worst run of version 2 is better than the best run of version 1.

### Results by type of question

| Type of question | Number | Basic harness | Version 1 | Version 2 with thinking |
|---|---|---|---|---|
| Ordinary | 12 | 89% | 83% | 89% |
| Double counting | 10 | 63% | 83% | 97% |
| Lost rows | 4 | 58% | 58% | 83% |
| Unclear words | 8 | 12% | 62% | 92% |
| Incomplete months | 6 | 0% | 67% | 78% |

**Ordinary questions** do not need a better harness. The basic one is already as good as
version 2. All the improvement is in the questions with a trap.

**An example:** "How many orders has our most frequent customer placed?" Version 1
answered 1 in two of three runs, because it counted `customer_id`. Version 2 found the
correct answer, 17, every time. The basic harness answered 1 in all three runs.

### Is the comparison with the basic harness fair?

Only partly. Nobody told the basic harness what "revenue" means in this project, or which
months are complete. In the 14 questions about unclear words and incomplete months, it
often had to guess. So I also looked at the two groups separately:

| Questions | Basic harness | Version 1 | Version 2 with thinking |
|---|---|---|---|
| 14 questions that depend on the shop's own rules | 7% | 64% | 86% |
| 26 other questions | 74% | 79% | 91% |

- **Most of the gain is in the first group.** Here the harness mainly gives the model
  *information* that it did not have before.
- **In the second group, the gain is smaller but still there.** Version 2 answers 4.3 of
  these 26 questions more than the basic harness (95% of the imaginary exams: 1.3 to 7.7).
  For version 1, the gain is only 1.3 questions, and that could be luck.

## 7. What I learned

**Test on new questions.** Version 1 looked twice as good as the basic harness until I
gave it questions it had not been built for.

**One run is not enough.** The same version can get 27 questions right in one run and
32 in the next. Small differences between single runs mean nothing.

**A small test can also hide an improvement.** With 20 questions and one run, version 1
was only 2 answers better than the basic harness, which could have been luck. With 40 other
questions and three runs, it was 9 answers better (95% of the imaginary exams: 4 to 15).

**Tell the model the rules of the company.** Half of the basic harness's answers were
wrong, and two thirds of these mistakes were in questions that depend on the shop's own
rules. A model cannot know what a shop means by "revenue" unless someone tells it.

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
- Version 2 contains several changes, and I did not test each one alone.
- The three new checks gave a warning in only 2 of 240 conversations in the second final
  exam, and both answers were correct anyway. So I have no evidence that the new checks
  help. Most of the gain probably comes from the better definitions and the final review.
- The Olist data is public, so the model may remember parts of it from its training. In a
  few conversations it wrote things like "typically in the Olist dataset". On a company's
  private data, the results could be different.

**Ideas for later:** test every change alone, other models, and an outside benchmark
such as [DABstep](https://huggingface.co/spaces/adyen/DABstep).

## 9. Setup and baseline

This section has everything you need to compare your own work with these results.

### Hardware

Every answer of the model was produced on **one NVIDIA L4 GPU (24 GB)** in Google Colab.
This was the largest GPU I could use, and the project reached its limit:

- The model files alone have a size of about 19 GB.
- In the second final exam, 8 questions were answered at the same time at first. Then
  the GPU ran out of memory, and the program continued with 4.

So these are results for **a small model on a single 24 GB GPU**. A larger GPU would
allow larger models and more runs. I could not test that.

### Settings

| Setting | First test (steps 3 to 6) | Second final exam (steps 8 and 9) |
|---|---|---|
| Model | Qwen3.5-9B, not trained or changed | the same |
| Number format | bfloat16 (16 bits per number, not compressed further) | the same |
| Runs per question | 1 | 3 |
| Random choices | none, always the most likely word | small: temperature 0.6, top_p 0.95, top_k 20, seeds 1, 2 and 3 |
| Questions at the same time | 1 | 8, and 4 after the memory ran out. Basic harness: 4 |
| Replies per question | at most 8 | at most 8 |
| Length of a reply | at most 1,024 tokens | the same, plus up to 2,048 tokens for thinking |
| Time limit for the model's code | 60 seconds | the same |
| Same warning per question | no limit in the practice exam, then at most 2 times | at most 2 times |

In step 7 (the old questions), every setting was run once, with 8 questions at the same
time. There were random choices only in thinking mode.

The software was the newest version of the `transformers` library at that time (5.9 or
later). I did not record the exact number.

### Baseline numbers

40 new questions, three runs, so 120 answers per version:

| | Basic harness | Version 1 | Version 2 without thinking | Version 2 with thinking |
|---|---|---|---|---|
| **Correct answers** | 50.8% | 74.2% | 87.5% | **89.2%** |
| Silent errors | 49.2% | 24.2% | 11.7% | 10.8% |
| No answer | 0% | 1.7% | 0.8% | 0% |
| GPU time per question | 11 seconds | 18 seconds | 26 seconds | 62 seconds |
| Tokens per question | 4,400 | 5,600 | 8,400 | 10,200 |

If you want one number to beat, take **87.5%** for a fast version and **89.2%** without a
time limit.

### Test your own version

You can test another model with the same harness and the same questions:

```python
from exam.compare import load_runs, score_per_run
from exam.run_exam import run_exam_together
from exam.second_final_questions import SECOND_FINAL_QUESTIONS
from harness.data import download, load_tables
from harness.model import QwenModel
from harness.versions import set_up

tables = load_tables(download())
model = QwenModel("name-of-another-model")   # a chat model from Hugging Face

for run in [1, 2, 3]:
    settings = set_up("v2_no_thinking", model, tables, seed=run)
    run_exam_together(f"mine_run{run}", SECOND_FINAL_QUESTIONS, model, folder="results/mine", **settings)

print(score_per_run(load_runs("results/mine", ["mine"], [1, 2, 3], SECOND_FINAL_QUESTIONS, tables)))
```

To test another harness, change the instructions in `harness/prompt.py`, the checks, or
the settings in `harness/versions.py`.

**Please keep the comparison fair:** if you read the mistakes in these 40 questions and
improve your version with them, they are practice questions for you, too. Then you need
new questions, as I did.

## 10. The code

The notebooks explain the project step by step, so they are the best place to start.
Notebooks 03 to 08 show real results and conversations with the model.

**Libraries:** the harness is about 800 lines of normal Python, without an agent framework.
`transformers` loads and runs the model, and `pandas` works with the tables. The loop, the
sandbox and the checks are my own functions, so every step can be read and changed.

```
Olist-Analyst-Harness/
├── harness/
│   ├── data.py                    # loads the tables, lists and tests the links between them
│   ├── definitions.py             # what "revenue", "customer" and "month" mean here
│   ├── prompt.py                  # the instructions and table descriptions for the model
│   ├── model.py                   # loads Qwen and sends it messages
│   ├── checks.py                  # version 1: warns about double counting, lost rows and incomplete months
│   ├── more_checks.py             # version 2: three more checks
│   ├── versions.py                # the settings of the basic harness, version 1 and version 2
│   ├── sandbox.py                 # runs the model's code in a separate process
│   └── agent.py                   # the loop: ask the model, run its code, show the result, ask for a review
├── exam/
│   ├── questions.py               # practice exam: 20 questions, answers and typical mistakes
│   ├── final_questions.py         # first final exam: 20 new questions for version 1
│   ├── second_final_questions.py  # second final exam: 40 new questions for version 2
│   ├── run_exam.py                # lets one harness version take an exam, saves the logs
│   ├── grading.py                 # grades answers: correct, trap, wrong or no answer
│   ├── compare.py                 # compares versions, also over several runs
│   └── make_chart.py              # grades all saved answers and draws the charts
├── notebooks/
│   ├── 01_know_the_data.ipynb     # step 1: the tables, their links and the traps in them
│   ├── 02_the_exam.ipynb          # step 2: the questions, the answers and the grader
│   ├── 03_basic_harness.ipynb     # step 3: Qwen takes the exam (needs a GPU)
│   ├── 04_definitions_and_checks.ipynb  # steps 4 and 5: four versions compared (needs a GPU)
│   ├── 05_final_exam.ipynb        # step 6: the first final exam (needs a GPU)
│   ├── 06_version_2.ipynb         # step 7: version 2 on all 40 old questions (needs a GPU)
│   ├── 07_second_final_exam.ipynb # step 8: the second final exam (needs a GPU)
│   └── 08_basic_on_new_questions.ipynb  # step 9: the basic harness on the same questions (needs a GPU)
├── tests/
│   ├── test_data.py               # tests data.py on tiny made-up tables
│   ├── test_grading.py            # tests the grader and the exams
│   ├── test_checks.py             # tests the three checks and the definitions
│   ├── test_agent.py              # tests the loop and the sandbox with a pretend model
│   └── test_version_2.py          # tests the parts added in version 2
├── results/                       # practice exam: every conversation, one file per version
│   ├── final/                     # first final exam: the same
│   ├── version_2_practice/        # version 2: the 40 old questions, one file per setting
│   └── second_final/              # second final exam: twelve files, three runs of four versions
├── images/
│   ├── first_experiment.png       # the chart for version 1
│   ├── second_experiment.png      # the chart for version 2
│   └── how_sure.png               # the gain of version 2 in 10,000 imaginary exams
├── data/                          # put the CSV files here (not uploaded to GitHub)
├── requirements.txt               # Python packages
└── LICENSE                        # MIT licence for the code
```

## 11. Run it yourself

There are three ways to use this project. The difference is what your computer needs.

| What you want | What you need | How |
|---|---|---|
| **A. Look at the results** | Only a browser | Open the [notebooks](notebooks/) here on GitHub. Notebooks 01 to 08 show their results |
| **B. Check my results** | A normal computer with Python, no GPU | Run the tests, grade the saved answers again, draw the charts |
| **C. Let the model answer questions** | A GPU with 24 GB of memory | Google Colab with an L4 GPU |

### B. Check my results on a normal computer

The model's answers are saved in `results/`, so you do not need the model to grade them.
Open a terminal and run:

```
git clone https://github.com/Hossein-1991/Olist-Analyst-Harness
cd Olist-Analyst-Harness
pip install -r requirements.txt
```

Then choose what you want to do:

| Command | What it does |
|---|---|
| `python -m pytest` | Tests the code with small made-up tables |
| `python -m exam.make_chart` | Grades all saved answers again, prints the scores and draws the charts |
| `jupyter notebook` | Opens the notebooks. 01 and 02 run without a GPU |

The data is downloaded from Kaggle automatically, unless the CSV files are already in
`data/`.

### C. Let the model answer questions in Google Colab

You do not have to install anything on your computer. An L4 GPU in Colab usually costs
money (compute units).

**Ask your own question.** Open a new notebook on
[colab.research.google.com](https://colab.research.google.com), choose *Runtime → Change
runtime type → L4 GPU*, and run these two cells:

```python
!git clone https://github.com/Hossein-1991/Olist-Analyst-Harness
%cd Olist-Analyst-Harness
%pip install -q -U "transformers>=5.9" accelerate kagglehub
```

```python
from harness.agent import run_agent, show_conversation
from harness.data import download, load_tables
from harness.model import QwenModel
from harness.versions import set_up

tables = load_tables(download())
model = QwenModel()
settings = set_up("v2_no_thinking", model, tables)

log = run_agent("Which state has the most customers?", model, **settings)
print(log["answer"])
show_conversation(log)   # every step: code, results, warnings, review
```

Change the question and run the last three lines again to ask something else. The model is
wrong in about 1 of 9 answers, so look at its code before you trust a number.

**Repeat my experiments.** Open a notebook in Colab, choose the L4 GPU, and run all cells:
[03](https://colab.research.google.com/github/Hossein-1991/Olist-Analyst-Harness/blob/main/notebooks/03_basic_harness.ipynb) ·
[04](https://colab.research.google.com/github/Hossein-1991/Olist-Analyst-Harness/blob/main/notebooks/04_definitions_and_checks.ipynb) ·
[05](https://colab.research.google.com/github/Hossein-1991/Olist-Analyst-Harness/blob/main/notebooks/05_final_exam.ipynb) ·
[06](https://colab.research.google.com/github/Hossein-1991/Olist-Analyst-Harness/blob/main/notebooks/06_version_2.ipynb) ·
[07](https://colab.research.google.com/github/Hossein-1991/Olist-Analyst-Harness/blob/main/notebooks/07_second_final_exam.ipynb) ·
[08](https://colab.research.google.com/github/Hossein-1991/Olist-Analyst-Harness/blob/main/notebooks/08_basic_on_new_questions.ipynb)

- Notebooks 06 to 08 save new answers in your Google Drive.
- Notebooks 03 to 05 find my saved answers in `results/` and only show them. Delete the
  file of a version, for example `results/checks.json`, if you want the model to answer
  again.

**Safety:** the sandbox protects against crashes and endless loops, not against
attacks. Run the model's code in Colab or Docker, not directly on your own computer.

## 12. Small dictionary

| Word | Meaning in this project |
|---|---|
| **Language model** | An AI program that reads text and writes text. Here: Qwen3.5-9B, with about 9 billion learned numbers |
| **Token** | A piece of a word. Models read and write tokens, so their work is counted in tokens |
| **Join** | Putting two tables together with a shared column, such as the order number |
| **Silent error** | A wrong answer without any error message or warning |
| **Trap** | A place in the data where normal-looking code gives a wrong number |
| **Sandbox** | A separate process that runs the model's code, so that a crash does not stop the program |
| **Basic harness** | The harness without extra help: it describes the tables, runs the code and sends back the result |
| **Definition** | A rule in the instructions that says what a business word means |
| **Check** | A function that watches the model's code while it runs and warns about risky steps |
| **Practice exam** | Questions used to improve the harness. In machine learning: development set |
| **Final exam** | New questions, used only to measure. In machine learning: test set |
| **Run** | The model answers the whole exam once |
| **Seed** | A number that controls the random choices, so that a run can be repeated |
| **Baseline** | A result that others can compare their own result with |

## Licence and data

The code has an MIT licence. The data is the
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
licence CC BY-NC-SA 4.0 (non-commercial). It is not included in this repo. The results
use the version with 99,224 reviews. An older version has 100,000, which slightly
changes the answers to the review questions.
