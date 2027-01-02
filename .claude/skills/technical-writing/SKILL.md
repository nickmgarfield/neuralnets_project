---
name: technical-writing
description: Write or revise the README, guides, docstrings, comments and error messages of this library in plain, direct language. Use whenever you add or change any of them, and when a reviewer says the documentation is hard to follow.
---

# Technical writing for a Python library

Start with the writing principle in `CLAUDE.md`: use the standard term, and put the general case first. This skill
covers how to apply it to each kind of text.

The rules draw on the [Google developer documentation style guide](https://developers.google.com/style/api-reference-comments),
the [Google Python style guide](https://google.github.io/styleguide/pyguide.html), [Diátaxis](https://diataxis.fr/reference/),
[Make a README](https://www.makeareadme.com/) and the
[Python Packaging guide](https://packaging.python.org/en/latest/guides/making-a-pypi-friendly-readme/).

## Know which document you are writing

| Document | The reader wants to | So it contains |
|---|---|---|
| README | Decide in a minute whether the library helps, and try it | What it does, install, a working example, what it can answer, how accurate it is, limits |
| `examples/README.md` | See a real question answered | The question, the answer, a figure, the output, the assumptions |
| `birches/README.md` | Find the class or function for a task | Tasks, short examples, tables of names |
| Docstring | Call this one thing correctly | What it does, arguments with units, result, errors |
| Comment | Understand why the code does this | The reason or the source, never a repeat of the code |
| `docs/` papers | Judge the method | See `docs/style-guide.md` |

Don't mix them. A docstring is not the place for the story of a renovation, and a README is not the place for every
output of every example.

## Docstrings

1. **The first line stands alone.** Tools show it in lists without the rest. Name what the thing is or does.
   - Class: a noun phrase. "An oil boiler, from its rated output and service tag."
   - Function: a present-tense verb. "Computes the heat loss of a zone at one outdoor temperature."
   - Module: what you find in it. "Window types and their thermal properties."
2. **Then what a caller can't guess**: when to use it, what it assumes, which similar function to use instead.
3. **Arguments say what the value means, its unit if the name doesn't, and what the default does.** "Storm window, if
   there is one." Don't repeat the name in other words.
4. **Errors say what the caller did wrong**, in the positive: "A load is below zero."
5. **Limits come last**, in one sentence with a number when there is one: "Accurate to about 3% on laboratory tests."
6. Give the main classes a short example with realistic numbers.

## README

1. One sentence that says what the library does, with no metaphor.
2. Install, then the shortest example that gives a useful result, with its output.
3. What questions it answers, each with one figure or a few lines, and a link to the full example.
4. How accurate it is, in one table. Link to the evidence.
5. What it can't do. Plainly, in one list.
6. Where the rest of the documentation is, how to contribute, the license.

Move anything longer than a screen to its own page and link to it. Address the reader as "you".

## Sentences

- One idea per sentence, with the subject and verb near the start.
- Write noun phrases the trade uses ("heat loss coefficient", "part-load efficiency"), and avoid chains of "of": not
  "the share of the leaks of a building that pass through the sashes of its windows" but "the fraction of a house's air
  leakage that comes through its windows".
- Say "fraction" for 0 to 1 and "percent" for 0 to 100.
- Contractions are fine.
- Explain a term once, where it first matters. Don't avoid it.

## Check before you commit

Read only the first lines of every docstring in the module, in order. They should work as a table of contents for
someone who has never seen the code. Then read the whole text aloud, and rewrite every sentence you stumble on.
