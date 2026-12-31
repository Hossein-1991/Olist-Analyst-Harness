"""Build the instructions the model gets before every question."""
from harness.data import LINKS
from harness.definitions import DEFINITIONS, DEFINITIONS_V2

BASIC = """You are a data analyst for Olist, an online marketplace in Brazil.
Answer the user's question by writing Python code that uses pandas.

In every reply, do exactly ONE of these two things:

1. Run code. Write one block like this:
```python
print(orders.shape)
```
You will then receive what the code printed.

2. Give the final answer, once the printed results show it:
ANSWER: <only the value, without units or explanation>

Rules:
- The tables below are already loaded as pandas DataFrames, with these names.
- pd and np are already imported.
- Each code block starts fresh. Variables from earlier blocks are gone.
- Use print() to see results.
- Round numbers to 2 decimals, and give percentages as numbers from 0 to 100.
"""


def describe_tables(tables):
    """Describe every table in text, because the model cannot see them."""
    lines = ["TABLES"]
    for name, table in tables.items():
        lines.append(f"\n{name} ({len(table):,} rows)")
        for column in table.columns:
            filled = table[column].dropna()
            example = str(filled.iloc[0])[:40].replace("\n", " ") if len(filled) else ""
            lines.append(f"  {column} ({table[column].dtype}), e.g. {example}")
    lines.append("\nHOW THE TABLES CONNECT")
    for table, column, target in LINKS:
        lines.append(f"  {table}.{column} -> {target}.{column}")
    return "\n".join(lines)


def build_instructions(tables, definitions=False, version=1):
    parts = [BASIC, describe_tables(tables)]
    if definitions and version == 2:
        rules = "\n".join(f"- {text}" for text in DEFINITIONS_V2.values())
        parts.append(
            "\nBUSINESS DEFINITIONS (use a definition only if the question uses that word)\n" + rules
        )
    elif definitions:
        rules = "\n".join(f"- {text}" for text in DEFINITIONS.values())
        parts.append("\nBUSINESS DEFINITIONS (always follow them)\n" + rules)
    return "\n".join(parts)
