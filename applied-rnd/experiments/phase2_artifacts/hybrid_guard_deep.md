## Deep-dive — Hybrid polarity guard design

- Same 180-phrase stress set, augmented vocabulary, beam=16, candidate paths computed once per phrase for paired guard comparison. Guard bits are derived from intended tokens (oracle guard header) to compare guard designs; received payload still AWGN noisy.

### 6 dB guard design comparison
| Guard | Polarity rev. | Negation drop | Phrase cos | Exact slot | Guard flag mismatch | Presence-match but reversal | Presence match fraction |
|---|---|---|---|---|---|---|---|
| presence4 | 62.7% | 52.9% | 0.653 | 29.0% | 57.8% | 60.5% | 42.2% |
| pres3_scope1 | 62.7% | 51.0% | 0.652 | 29.0% | 48.9% | 60.3% | 40.6% |
| checksum4 | 62.7% | 64.7% | 0.650 | 28.9% | 65.0% | 58.6% | 38.9% |
| presence4_scope5 | 62.7% | 52.9% | 0.653 | 29.0% | 57.8% | 60.5% | 42.2% |
| checksum5 | 62.4% | 64.7% | 0.651 | 28.9% | 66.7% | 58.6% | 38.9% |

### 10 dB guard design comparison
| Guard | Polarity rev. | Negation drop | Phrase cos | Exact slot | Guard flag mismatch | Presence-match but reversal | Presence match fraction |
|---|---|---|---|---|---|---|---|
| presence4 | 40.9% | 13.7% | 0.872 | 65.4% | 21.1% | 40.1% | 78.9% |
| pres3_scope1 | 40.6% | 13.7% | 0.871 | 65.2% | 16.7% | 39.9% | 76.7% |
| checksum4 | 41.5% | 37.3% | 0.870 | 64.8% | 30.0% | 38.6% | 70.6% |
| presence4_scope5 | 40.6% | 13.7% | 0.872 | 65.4% | 21.1% | 40.1% | 78.9% |
| checksum5 | 41.2% | 37.3% | 0.870 | 64.8% | 30.0% | 38.6% | 70.6% |

### Beam width ablation at 6 dB (presence4 guard, first 90 phrases)
| Beam width | Polarity rev. | Negation drop | Phrase cos | Exact |
|---|---|---|---|---|
| 8 | 61.9% | 46.7% | 0.646 | 29.6% |
| 16 | 58.0% | 43.3% | 0.643 | 29.3% |
| 32 | 59.1% | 40.0% | 0.643 | 29.6% |
