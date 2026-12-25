# How many hits must change when the score stays the same?

**补充结论**　同样命中 1,438 次时，任何只从自己返回的记忆取票的回放，最多保留原来的 1,195 次。至少要换掉 **243 次，占 16.90%**。其中 239 次连单独实现都不可能，再加上同一条轨迹必须共享历史的约束，最少又要换 4 次。这里允许重排器提前看到未来并自由选择采纳哪些票，因此这个下界对不知道未来的同规则重排器也成立。该结论来自同一份日志的事后分析，已纳入英文稿 Figure 1b、第 3.4 节和第 6.1 节。

## Question and scope

This post hoc analysis supplies Figure 1b and the equal-score bounds and pooled witness in the article. It uses the same four samples, strict release times, empty initial counts, recorded positive votes, fixed panels, BM25 tie order and top-three count ranker. A grant on an omitted item is forbidden. The replay may decline any visible vote. It may use hindsight. We keep one history per repository and pool the hits. We do not require equal scores in each repository.

Let F be the set of hit identities in the original full-history run. A positive vote is identified within a repository by its session, fact and index among positive votes on that fact in that session. For a closed replay with hit set R, write H = |R| and I = |R ∩ F|. We measure replacements by |F ∖ R| when H = |F|. This also equals |R ∖ F|. The symmetric difference is twice as large.

## Three exact bounds

|Question|Upper bound|Attaining pair (H, I)|
|---|---:|---:|
|Most hits H|1,439|(1,439, 1,194)|
|Most original hits I, even at a different score|1,196|(1,437, 1,196)|
|Most H + I|2,633|(1,438, 1,195)|

All three displayed pairs attain the last bound. If H = 1,438 then I ≤ 2,633 − 1,438 = 1,195. Hence 1,438 − 1,195 = **243** original hits must be omitted. The witness below attains equality. The bound for I alone already rules out retaining all but 239 hits. In detail, 239 are individually impossible, at least 242 must be lost together, and 243 must be lost at the original total. There need not be a fixed set of four more individually impossible events.

### A schedule reaching the bound

|Sample|Scored repositories|Full-history hits|Replay hits|Hits shared|Original hits missed|New hits|
|---|---:|---:|---:|---:|---:|---:|
|A|88|471|480|412|59|68|
|B|63|256|266|220|36|46|
|C|59|395|399|319|76|80|
|D|67|316|293|244|72|49|
|All|277|1,438|1,438|1,195|243|243|

The [schedule](witness.json) lists each scored repository as `[sample, repository, H, I, accepted]`. Each entry in `accepted` contains the session and fact for one accepted unit. All other grants are declined. Repositories without scored events can decline every grant. The 121 grants are one attaining construction. We did not minimize this number. The paper also gives a simpler construction that switches one repository to accept-all. That construction matches the score without optimizing overlap. [Per-repository hit intersections](../figo/overlap.csv) describe the maximizing witness used here.

## Why the upper bounds hold

Fix nonnegative weights a and b. Each scored hit has weight a, plus b if its identity belongs to F. These weights depend only on the already computed reference. Thus maximizing aH + bI is the same count-replay decision problem with different nonnegative rewards. Giving a hit extra reward does not give it extra votes to spend.

Consider any unrestricted closed schedule. For each fact keep only the accepted vote that becomes available first, breaking equal release times by any fixed order. At each decision the retained count is the indicator that the original count was positive. The relative order of all zero-count keys is unchanged. Every positive key still beats every zero-count key. Allow the positive keys to break ties in any order at each query. They can reproduce the original ordering. Every retained grant is therefore possible in the relaxed process, including when sessions overlap.

When at least three positive keys are present, those keys fill all slots. None can receive another retained grant, so taking the three largest current rewards is an upper bound with no effect on future transitions. Otherwise the ordering of zero-count keys fixes all remaining slots. The program tracks both active keys and release dates for pending units. It can omit a grant released after the last chance for that key to score. Weakening such a key cannot remove a later reward or a useful grant for another key. The original schedule can always skip any newly available updates. Identical states share the best prefix value. Independent repositories have additive optima.

The upper pass uses the three weight pairs (1,0), (0,1), and (1,1). A separate feasible pass uses the real tie order and accepts at most one unit per key. At each state it keeps one path for each distinct H among prefixes maximizing H + I. Suffixes available from identical states are identical. Combining repository solutions gives the three displayed pairs, proving tightness here. One retained unit need not suffice on other workloads. The program fails if its evidence does not close these bounds.

## Reproduction

Use the artifact root and Python 3.11 without optimization. These checks require only the standard library. The output file must be new.

```bash
python -B -S supplement/overlap.py --out rerun-overlap.json
python -B -S supplement/validate.py .
```

[The optimizer](overlap.py) checks each reported path by replaying the original panels using BM25 scores. [The separate checker](validate.py) enumerates all decisions for 500 short synthetic histories and checks the bounds against the exact solutions. It then replays the stored witness with an untruncated historical sum on all panels of all 277 scored repositories. The checker validates the constructive side. Rerun the optimizer to recalculate the upper bounds.

The results describe a deterministic event-overlap question on one source. They provide no estimate of online accuracy, agent behavior under a different ranking, or how often evaluators rely on an unavailable feedback channel. The percentage uses 1,438 full-history hits as its denominator. It is distinct from the coverage gap computed over 2,282 scored votes.
