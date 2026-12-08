# Audio tagger threshold, chosen on the dev subset

- Dev clips scored: **150** (labels for 149; 0 labelled clips without tagger output)
- Audible labels: 342, of which 320 map to AudioSet (22 have no AudioSet class and are left out)
- Rule fixed in advance: highest F2, ties broken by precision.
- **Chosen: `PANNs >= 0.1 or BEATs >= 0.5`**  (recall 0.716, precision 0.552, F2 0.676)

| Rule | Recall | Precision | F2 | AudioSet classes fired / clip |
|---|---|---|---|---|
| mean >= 0.1 | 0.759 | 0.418 | 0.653 | 8.3 |
| mean >= 0.15 | 0.722 | 0.521 | 0.670 | 5.7 |
| mean >= 0.2 | 0.675 | 0.593 | 0.657 | 4.3 |
| mean >= 0.25 | 0.641 | 0.699 | 0.651 | 3.3 |
| mean >= 0.3 (pilot setting) | 0.575 | 0.781 | 0.607 | 2.6 |
| max >= 0.1 | 0.838 | 0.294 | 0.611 | 14.5 |
| max >= 0.15 | 0.797 | 0.365 | 0.645 | 9.9 |
| max >= 0.2 | 0.741 | 0.430 | 0.647 | 7.4 |
| max >= 0.25 | 0.719 | 0.485 | 0.655 | 6.0 |
| max >= 0.3 | 0.694 | 0.540 | 0.656 | 5.0 |
| PANNs >= 0.1 or BEATs >= 0.2 | 0.762 | 0.406 | 0.649 | 8.4 |
| PANNs >= 0.1 or BEATs >= 0.3 | 0.744 | 0.479 | 0.670 | 6.7 |
| PANNs >= 0.1 or BEATs >= 0.4 | 0.728 | 0.518 | 0.673 | 5.9 |
| PANNs >= 0.1 or BEATs >= 0.5 **(chosen)** | 0.716 | 0.552 | 0.676 | 5.4 |
| PANNs >= 0.15 or BEATs >= 0.2 | 0.750 | 0.418 | 0.647 | 7.8 |
| PANNs >= 0.15 or BEATs >= 0.3 | 0.722 | 0.502 | 0.664 | 5.8 |
| PANNs >= 0.15 or BEATs >= 0.4 | 0.703 | 0.550 | 0.666 | 4.9 |
| PANNs >= 0.15 or BEATs >= 0.5 | 0.691 | 0.600 | 0.670 | 4.3 |
| PANNs >= 0.2 or BEATs >= 0.2 | 0.741 | 0.430 | 0.647 | 7.4 |
| PANNs >= 0.2 or BEATs >= 0.3 | 0.706 | 0.517 | 0.658 | 5.3 |
| PANNs >= 0.2 or BEATs >= 0.4 | 0.688 | 0.577 | 0.662 | 4.4 |
| PANNs >= 0.2 or BEATs >= 0.5 | 0.662 | 0.640 | 0.658 | 3.8 |
| PANNs >= 0.3 or BEATs >= 0.2 | 0.731 | 0.440 | 0.646 | 7.2 |
| PANNs >= 0.3 or BEATs >= 0.3 | 0.694 | 0.540 | 0.656 | 5.0 |
| PANNs >= 0.3 or BEATs >= 0.4 | 0.659 | 0.613 | 0.650 | 3.9 |
| PANNs >= 0.3 or BEATs >= 0.5 | 0.613 | 0.696 | 0.628 | 3.1 |

For comparison only (not candidates):

| Rule | Recall | Precision | F2 | Fired / clip |
|---|---|---|---|---|
| PANNs alone >= 0.2 | 0.625 | 0.688 | 0.637 | 3.3 |
| PANNs alone >= 0.3 | 0.550 | 0.774 | 0.584 | 2.4 |
| BEATs alone >= 0.3 | 0.644 | 0.551 | 0.623 | 4.5 |
| BEATs alone >= 0.5 | 0.484 | 0.735 | 0.520 | 2.2 |

Scores are clip level: a class fires if it stays above threshold for at least min_dur. For max and or rules each model's sustained score is taken separately, a close approximation.
