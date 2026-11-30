# Follow-up experiments

Added after the submission, with AI assistance (Claude). Code: [`../src/`](../src/). Numbers: [`../results/`](../results/).

## Search
Cost and optimality do not depend on how ties are broken, but the number of expanded cells does. The notebook's 40 is the largest count seen over 5,000 random tie orders. How much alpha-beta saves depends on which move it tries first.

| Depot floor, ties broken at random | Fewest cells | Median | Most |
| --- | --- | --- | --- |
| Manhattan distance | 25 | 36 | 40 |
| h = 0 | 51 | 52 | 53 |

| Matches | Minimax | Alpha-beta, take 1 first | Alpha-beta, take 2 first |
| --- | --- | --- | --- |
| 10 | 232 | 122 | 68 |
| 20 | 28,656 | 5,407 | 803 |
| 30 | 3,524,577 | 199,503 | 21,353 |

With 300 iterations the search is reliable up to about 11 matches and falls to a coin flip by 14. More iterations bring it back.

| Matches | Iterations | Seeds | Winning move chosen |
| --- | --- | --- | --- |
| 7 | 300 | 500 | 100% |
| 10 | 300 | 500 | 100% |
| 13 | 300 | 500 | 77% |
| 16 | 300 | 500 | 52% |
| 13 | 1,000 | 200 | 100% |
| 16 | 1,000 | 200 | 68% |
| 16 | 3,000 | 200 | 100% |

## Learning from data
In the notebook's draw all 20 test deliveries lie inside the training range, so the degree-9 error comes from swings between the training points. Other draws are often far worse because the curve is also used beyond the ends. The learning rate 0.05 is below the largest stable value of 0.080 for these data.

| Polynomial degree | Median test error | 90th percentile |
| --- | --- | --- |
| 1 | 4.7 | 7.4 |
| 3 | 6.6 | 20.1 |
| 9 | 89,049.2 | 547,343,703.7 |

| Deliveries to learn from | Mean slope w | Typical distance from 4 |
| --- | --- | --- |
| 10 | 3.982 | 0.352 |
| 30 | 3.997 | 0.194 |
| 100 | 4.001 | 0.105 |
| 1,000 | 3.999 | 0.033 |

The notebook says itself that k should be chosen on a validation set. Here k was compared on the test deliveries, so 0.950 is an optimistic figure for the chosen k. Before the split each class has exactly 40 deliveries, so the majority class of the training half is the minority of the test half: k = 40 cannot reach 0.5 when the training half is unbalanced.

## Uncertainty
The sensor is worth something only for priors between 0.014 and 0.333. Outside that range neither reading changes the action.

## Reward
The notebook's seed 0 succeeded with epsilon 0.3. More exploration succeeds more often but earns less while learning. Starting every Q at 1 and acting greedily, with no random actions at all (added), also ends with the best action in every cell.

| Epsilon (500 episodes) | Seeds with optimal actions | Mean return, last 100 |
| --- | --- | --- |
| 0 | 0.0% | 0.500 |
| 0.1 | 0.7% | 0.496 |
| 0.3 | 83.0% | 0.664 |
| 0.5 | 100.0% | 0.644 |
| 1 | 100.0% | 0.505 |

On this two-route problem, removing the group baseline made no visible difference. A group of 2 learns nothing in more than half of its updates.

| Setting, 100 updates | Median P(B) | 5th percentile | Above 0.95 | Groups with equal rewards |
| --- | --- | --- | --- | --- |
| group of 8, group mean | 0.980 | 0.963 | 99% | 4.4% |
| group of 8, no baseline | 0.984 | 0.964 | 99% | 4.5% |
| group of 2, group mean | 0.971 | 0.881 | 79% | 55.1% |
| group of 32, group mean | 0.981 | 0.974 | 100% | 0.0% |
