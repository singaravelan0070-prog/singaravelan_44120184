# AI-55 Test Log

> Record actual execution results before submission. The rows below are a test plan/template; do not claim they passed until you run them.

| # | Test input / scenario | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|
| 1 | Valid CSV with 180 rows | Loads and previews data | Pending | Pending |
| 2 | CSV missing `device` | Clear missing-column error | Pending | Pending |
| 3 | Empty CSV | Clear empty-file error | Pending | Pending |
| 4 | Stars value is 0 | Validation error | Pending | Pending |
| 5 | Duplicate review_id | Validation error | Pending | Pending |
| 6 | Invalid review_date | Validation error | Pending | Pending |
| 7 | Review requests two features | AI may create two assignments for the same review | Pending | Pending |
| 8 | Tamil-language review | Classify by meaning where possible | Pending | Pending |
| 9 | Groq API key missing | Clear API key message | Pending | Pending |
| 10 | Groq returns malformed/empty JSON | Clear analysis error; no false counts | Pending | Pending |
| 11 | Two reviews map to one item | Pandas distinct review_id count equals 2 | Pending | Pending |
| 12 | Same review assigned twice to one item | Distinct review count remains 1 | Pending | Pending |

## Prompt improvement experiment

- Original prompt: classify reviews and group similar requests into stable item keys.
- One planned change: explicitly instruct the model to split multiple distinct actionable requests in one review and reuse stable keys for semantically similar requests.
- Before result: Pending measurement.
- After result: Pending measurement.
- Conclusion: Complete only after rerunning the same test set and comparing cluster quality.

## Responsible AI checks

- [ ] Usernames/handles are redacted before sending review text.
- [ ] No real personal or confidential review data was used in testing.
- [ ] Manually inspect at least three clusters for incorrect grouping.
- [ ] Confirm counts are derived from review IDs in Pandas, not model-generated totals.
