## Deep-dive — OOV guardrail generalization

- Prefix-negation OOV set: **27** generated words (un-/non-/in-/im-/dis- + base polarity word; wordfreq≥1.5; distribution {'anti': 1, 'dis': 2, 'helpless': 1, 'in': 3, 'lightless': 1, 'non': 1, 'smokeless': 1, 'un': 17}). Expected polarity is the flipped stem polarity.
- GloVe synonym OOV set: **120** common English OOV words with nearest base polarity seed cosine ≥0.62 (60 positive + 60 negative); expected polarity is the seed polarity.

### Prefix set
| Snapper | Polarity match | Mismatch | Opposite | Mean cos to snap | Changed vs base no-guard |
|---|---|---|---|---|---|
| base_no_guard | 3.7% | 96.3% | 25.9% | 0.627 | 0.0% |
| base_guard | 92.6% | 7.4% | 0.0% | 0.335 | 96.3% |
| aug_no_guard | 40.7% | 59.3% | 14.8% | 0.482 | 40.7% |
| aug_guard | 92.6% | 7.4% | 0.0% | 0.321 | 96.3% |

### Synonym set
| Snapper | Polarity match | Mismatch | Opposite | Mean cos to snap | Changed vs base no-guard |
|---|---|---|---|---|---|
| base_no_guard | 53.3% | 46.7% | 0.0% | 0.737 | 0.0% |
| base_guard | 54.2% | 45.8% | 0.0% | 0.737 | 0.8% |
| aug_no_guard | 53.3% | 46.7% | 0.0% | 0.737 | 0.8% |
| aug_guard | 54.2% | 45.8% | 0.0% | 0.737 | 0.8% |
