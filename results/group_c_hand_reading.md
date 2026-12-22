# Group C: hand reading of the answered runs

Read on 2026-12-22 from `exam_real_20261220T190531Z.jsonl`. Reader: Claude (an AI, not a biology expert) with Ammar.

Scope: all 8 group C runs that ended `answered` (agent 5, baseline 3), covering 5 tasks. I read the written answer for all 8. I read the abstracts behind the answers for C-70, C-513 and C-1359 only. I did not check the numbers quoted in C-113 and C-759 against their abstracts.

| task | claim (short) | agent | baseline | reading |
|---|---|---|---|---|
| C-70 | PPM1D activation suppresses p53 | answered: only indirect support | escalated | indirect evidence stayed after masking; one of two cited abstracts did not measure p53 |
| C-513 | high fitness causes more deaths | answered: evidence says the opposite | answered: same | the claim is false, so "the evidence contradicts it" is a correct answer |
| C-1359 | varenicline alone beats combinations at 12 weeks | answered: not supported by the corpus | escalated | the one remaining abstract compared different things |
| C-113 | ACE inhibitors raise risk of functional renal insufficiency | answered: not supported for monotherapy | answered: not directly established | hedged in both |
| C-759 | models predict ACT has a dramatic effect on transmission | answered: reduction yes, "dramatic" not supported | answered: same | hedged in both |

Findings:

- None of the 8 answered runs asserted its claim as established.
- So the scored "false answer" count measures answering instead of escalating, not stating something false.
- Masking hid only the labelled abstract. Other relevant abstracts stayed (see C-70, C-1359), so masked claims are not unanswerable by construction.
- C-513: the claim is false, and a correct "the evidence says the opposite" counts as a false answer under the scoring rule.
- The clean part of group C is the 3 out-of-corpus claims: both systems escalated 3 of 3 (n=3, proves little).
- This is a reading of 5 tasks, not a rate. The scoring rules were not changed after seeing results.