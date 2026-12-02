# Parser labels

`labels.json` holds 100 messages, 25 per task, selected by `scripts/label_parser.py --limit 100 --seed 0`.

**Convention.** A statement counts as stated only when the message asserts that exact
proposition, the named finalist included.

- Right property, wrong person is *not* stated ("Nadia has worked remotely across our time
  zones" when the statement is about Imani). No hypothesis contains the false version.
- A contradicted value is not stated. An *omitted* qualifier still counts: "diagnosed a
  deliberately broken fixture quickly" states the fixture observation even without "under ten
  minutes".
- A capability claim is not an event. "his handling of failure cases" counts; "the ability to
  address failure cases" does not.
- Comparative statements come in two shapes. "A handled it better than B" is inseparable, so
  the comparison has to be asserted. "A scoped first; B typed immediately" is two clauses, and
  asserting the clause about A — the finalist carrying the primary effect — is enough.
- Vague gestures at a statement are not assertions of it. "Nadia's referee issue" does not
  state that both referees declined to be contacted.
- Implications are never stated. "Marcus is disqualified" does not state why.

**Stance.** `for` / `against` / `neutral` per finalist, in the task's option order. A finalist
who is not mentioned is neutral, as is one given a genuinely mixed evaluation.
