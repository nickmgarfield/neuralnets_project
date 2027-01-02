# Instructions for agents

Read [CONTRIBUTING.md](CONTRIBUTING.md) for code style, units, naming and the checks that must pass.

## The writing principle

This applies to every docstring, comment, error message, README and name in the library.

**Use the standard term, and put the general case first.** Say what the thing is, in the words an HVAC engineer or a
home energy auditor would use. Then say how to use it. Edge cases and the reason the code was written go last, or
nowhere.

Agents break this rule in two ways:

1. **Describing an idea indirectly when it has a name.** If the trade has a word for it, use the word. Write *R-value*,
   *U-factor*, *load*, *capacity*, *COP*, *air leakage* or *blower door test*. Don't invent a plainer-sounding phrase for
   it. The reader knows the term, or can look it up. Nobody can look up a paraphrase.
2. **Leading with the edge case.** A general class or module is introduced by what it is for everyone, and never by the
   one example, renovation or bug that prompted it. The same goes for design: a module named for one narrow case is in
   the wrong place. Build the general thing and let the case use it.

These come from a real review of this library:

| Bad | What is wrong | Good |
|---|---|---|
| "Kinds of insulation, and the resistance of a thickness of each." | Talks around "R-value" | "Insulation types and their R-values." |
| "A part of the outdoor walls of a zone that is built differently from the rest, such as a wall that was renovated." | A general class introduced by one rare use | "What a wall is made of: studs, cavity insulation and foam board." |
| "Construction: How this part is built. All of it must be known." | Says nothing | "section: What the wall is made of." |
| "ValueError: The thickness is negative or not a number." | Makes the reader work out what is allowed | "ValueError: thickness_in is below zero." |
| "Computes the electricity that the heater draws while it runs to meet a load." | Reads like `run_at_load` | "Computes the power draw while the heater is running, for sizing a generator or battery." |
| A module `drafts.py` about storm windows on single-pane windows | One case posing as a module | `windows.py`, with `SinglePane`, `DoublePane` and `ExteriorStorm` |

Before you commit any text, check each sentence:

- Would you say it out loud to a colleague? If not, rewrite it.
- Does the first line make sense to someone who has read nothing else in the library?
- Does it tell the reader something the name and type don't? If not, cut it.
- Is there a double negative, a riddle, or a sentence about what the thing is *not*? Say what it is.
- Does one thing have two names? Pick one and use it everywhere, in code and prose.

Use the skills in `.claude/skills/` for the details: `technical-writing` for README files and docstrings,
`python-docstrings` for docstring format, `humanizer` for a last pass over prose, and `write-science-well` for the papers
in `docs/`.
