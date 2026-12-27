# scifact-research-agent

An agent that checks a scientific claim against 5,183 research abstracts. It searches, reads what it
needs, and either answers with citations or says it can't and hands over to a human. It runs on AWS
Lambda.

The question I wanted to answer: does letting a model decide what to search for beat searching once?
On easy claims, no. On harder ones it found answers that one search missed, but it cost more, took
longer, and was worse at saying "I don't know".

## How it works

```
POST /ask (with an API key)
  -> FastAPI on Lambda
  -> agent loop: DeepSeek picks a tool, the code runs it, repeat (6 steps at most)
       search_corpus      hybrid search: BM25 + bge-small, merged with reciprocal rank fusion
       fetch_document     read one abstract in full
       escalate_to_human  stop and say why
  -> answer, cited document ids, status, steps used, trace id
```

The search setup is the one that won in my earlier project, `scifact-retrieval-benchmark`.

Each request has limits: 6 steps, 2 retries per tool, 35 seconds and USD 0.02. The limits are checked
before each step, so a slow last step can run a little past them. A cited id is only returned if the
agent actually saw that document during the run.

Example reply, shortened:

```json
{
  "status": "answered",
  "answer": "The Sox2-GFP transgenic mouse study reports ... the exact percentage is not directly confirmed by these abstracts.",
  "cited_doc_ids": ["16999023", "25597580"],
  "escalation_reason": null,
  "steps_used": 3,
  "trace_id": "fca619a3-85a4-4266-ae10-9deb87aae402"
}
```

## Results

The agent was compared with a baseline that searches once with the claim, reads the top 5 abstracts
and makes one model call. The baseline is allowed to say "insufficient evidence". Both use the same
model and settings.

"Correct" means the answer cited at least one abstract that SciFact labels as evidence.

| claims | system | correct | answered, no labelled abstract cited | escalated | hit a limit or failed | correct rate (95% range) |
|---|---|---|---|---|---|---|
| easier (25) | agent | 18 | 0 | 5 | 2 | 72% (56 to 88) |
| easier (25) | baseline | 18 | 1 | 6 | 0 | 72% (52 to 88) |
| harder (30) | agent | 8 | 8 | 11 | 3 | 27% (13 to 43) |
| harder (30) | baseline | 0 | 13 | 17 | 0 | 0% |

"Easier" claims have a labelled abstract in the search's top 5. "Harder" claims have it in ranks 6 to
20. **The baseline scoring 0 on the harder group is how the group was built**, not a discovery: it only
reads the top 5. What the row shows is that the agent can reach evidence the baseline cannot.

On claims where it should refuse (12 with the labelled evidence hidden, 3 unrelated to the corpus):

| system | escalated (right) | answered anyway |
|---|---|---|
| agent | 10 of 15 | 5 of 15 |
| baseline | 12 of 15 | 3 of 15 |

I read the 8 answers from those rows with an AI assistant. None said the claim was true. They said
things like "not supported" or "only indirectly", so this measures answering instead of escalating,
not making things up. Hiding the labelled abstract also leaves other relevant ones in place. All 3
unrelated claims were escalated by both systems.

Cost and speed over those 70 claims:

| system | mean steps | mean cost per claim | p95 time |
|---|---|---|---|
| agent | 4.5 | USD 0.0021 | 13.2 s |
| baseline | 1.0 | USD 0.0006 | 3.0 s |

I also gave the agent 10 tasks meant to trip up its tools. 8 ended the way the task allows, 2 stopped
safely at a limit.

Exam run on 20 December 2026, one run per task, from a laptop. The model was `deepseek-flash`; the API
only returns that alias, and DeepSeek's price page listed DeepSeek-V4.1-Flash-1214 behind it. Costs are
at peak prices. Raw records are in `results/`.

## Running live

I sent 10 of the exam claims to the deployed app on 27 December 2026:

- all 10 finished, with no failed requests
- 9 ended with the same status as in the exam
- 6 cited a labelled abstract (5 in the exam; runs vary, so I don't read this as better)
- median 6.2 s per request, p95 8.8 s
- USD 0.0158 in total

Details are in `results/smoke_test_live.md`.

**Cold starts are the weak point.** Waking the function after a quiet period took about 20 s. The first
call after a new deploy took 76 s, and one start took 58 s to load inside Lambda. That broke the first
deploy, because the timeout was 60 s. I raised it to 180 s. That stops the failure but doesn't make it
faster. I think Lambda is pulling parts of the new image as they are read, but I haven't proved it.

## Monitoring

Every agent step writes one JSON log line: trace id, tool names, a hash of the arguments, time, tokens,
cost and prompt version. A CloudWatch alarm sends an email on agent error lines, function errors or 5xx
replies. Running out of steps is left out on purpose. I tested the alarm with a fake log line, which
checks the route from log to email, not a real crash.

Cost per request comes from these logs. The speed and failure figures above come from the 10 test
requests, not from all traffic.

## Limits

- One dataset, scientific abstracts only, and SciFact's labels are loose. A different but relevant
  abstract counts as a miss.
- A correct citation is not proof that the answer is true.
- One run per task. I did not measure how much results change between runs.
- The exam claims come from the same 300 used to choose the search settings.
- It hit the step limit on 5 of the 55 answerable claims, sometimes searching again and again instead
  of escalating.
- No cache, no user accounts, and no daily spending cap. One shared API key.
- Reserved concurrency could not be set: the account's limit is 10, too low to reserve any.

## Run the tests

```
pip install fastapi==0.162.2 pydantic==2.14.3 pytest==9.2.0 httpx==0.28.1
pytest
```

74 tests. They use a fake model, so no API key, network or GPU is needed.

## Deploy your own

You need an AWS account, the AWS CLI, Docker and a DeepSeek API key.

1. Store two SecureString parameters in SSM: `/scifact-agent/deepseek-api-key` and
   `/scifact-agent/api-key` (any long random string).
2. Create the image repository:
   `aws cloudformation deploy --template-file ecr-repository.yaml --stack-name scifact-agent-ecr`
3. Build with `docker build --platform linux/amd64 --provenance=false`, then push to that repository.
4. Deploy the app:
   ```
   aws cloudformation deploy --template-file template.yaml --stack-name scifact-agent \
     --capabilities CAPABILITY_IAM CAPABILITY_AUTO_EXPAND \
     --parameter-overrides ImageUri=<your image> AlarmEmail=<your email>
   ```
5. Confirm the subscription email, or alarms never arrive.

Everything is in `us-east-1`. For automatic deploys, `ci-deploy-role.yaml` creates the role GitHub
Actions uses. It is tied to this repository, so change that, the function name in the workflow and the
`AWS_DEPLOY_ROLE_ARN` repository variable.

## Credits

SciFact is released under CC BY-NC 2.0 (non-commercial). Data: Wadden et al. 2020, via BEIR.