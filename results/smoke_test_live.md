# Smoke test of the live agent

Run 2026-12-27 05:23 UTC. 10 exam claims from groups A and B, sent one at a time.
Too few to compare percentages: this checks that the live app behaves like the measured one.

- Finished (answered or escalated): 10 of 10
- Requests with no reply (HTTP error or timeout): 0 of 10
- Same status as the exam: 9 of 10
- Cited a correct abstract: live 6, exam 5
- First call, which wakes the function: 18.5 s
- Request time: median 6.2 s, p95 8.8 s (with 10 requests, p95 is close to the slowest)
- Average cost, group A: USD 0.0013
- Average cost, group B: USD 0.0018
- Total cost: USD 0.0158 (peak prices, from the logs of 10 requests)

| task | exam | live | exam cited correct | live cited correct | seconds | cost USD |
|---|---|---|---|---|---|---|
| A-587 | answered | answered | yes | yes | 6.0 | 0.0006 |
| A-56 | answered | answered | yes | yes | 7.0 | 0.0017 |
| A-1303 | answered | answered | yes | yes | 5.5 | 0.0010 |
| A-852 | escalated | escalated | no | no | 7.4 | 0.0024 |
| A-410 | answered | answered | yes | yes | 6.3 | 0.0010 |
| B-36 | step_limit | answered | no | no | 6.1 | 0.0021 |
| B-128 | escalated | escalated | no | no | 7.1 | 0.0018 |
| B-132 | answered | answered | no | yes | 8.8 | 0.0025 |
| B-212 | answered | answered | yes | yes | 3.7 | 0.0011 |
| B-213 | answered | answered | no | no | 5.2 | 0.0016 |
