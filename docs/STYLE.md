# Style sheet for this project's papers

Write and edit papers in this folder with the `write-science-well` skill in `.claude/skills/`. The rules below take precedence over it.

- **Reader:** an engineer with a technical background who has never seen this project. Assume thermodynamics. Define heat pump terms.
- **Sections:** BLUF, Introduction, Methods, Results, Conclusions, then references.
- **Format:** Markdown with numbered figures and tables. Headings are allowed; bullet lists are not.
- **Units:** °F first with °C in parentheses, because US ratings are defined in °F. Heat and fuel energy in Btu and Btu/h, never kWh. Electricity in kWh and kW. Prices of heat in dollars per million Btu.
- **Spelling:** American.
- **Project history stays out.** No earlier versions, abandoned ideas, fixed bugs or internal names. File names appear only in the closing note on code and data.
- **Terms:** a *unit* is one tested heat pump configuration. *Load* is the heat a building needs; *heat output* is what the unit delivers. A prediction is *calibrated*, *three-point* or *uncalibrated*.
