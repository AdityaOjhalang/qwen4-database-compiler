# Scoreboard

| Task | Level | Try | Result | Minutes | What went wrong | What Qwen4's own tests missed |
|---|---|---|---|---|---|---|
| 1.1 pager + B+tree | hard | 1 | TIME (stopped at the old 25 min limit, GPU shared by 3; no try used) | 25 | Threw away 2 broken drafts of btree.py. No tests, no NOTES.md. Hidden judge: close() crashes, long keys corrupt | had written no tests yet |
| 1.1 pager + B+tree | hard | 2 | TIME (60 min, GPU shared; no failed try used). Hidden judge: does not pass | 60 | Pager good. Short keys good: 100k puts 17 s, scan lazy, cache limit kept, check() finds swapped pages, 1 MB entries right. Broken: random fuzz fails in 5 of 23 runs with mixed key lengths (delete, once put: "page N is not in the tree", "bad page type"). Freeing pages gets slower with the square of the count: one delete with a 1 MB key and value on 512-byte pages took 31 s and 7.7 million reads. No NOTES.md | all 52 own tests pass; they missed the rebalance bug with mixed key lengths and the slow delete |
| 1.1a fast free list | hard | 1 | PASS | 10 | Nothing. 150k allocate/free calls: own test 0.4 s, judge 0.7 s (limit 5 s). The 31 s delete now takes 0.01 s. Damaged lists are found, never a hang. Did not touch files it was told to leave | nothing found |
