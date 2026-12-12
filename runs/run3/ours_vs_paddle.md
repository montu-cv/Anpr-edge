# Our reader and PaddleOCR

## Reading only (correct plate corners given)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 42.5% | 13.0% | 66 | 7 |
| ccpd | ccpd_challenge | 200 | 65.5% | 32.0% | 72 | 5 |
| ccpd | ccpd_db | 200 | 60.5% | 37.5% | 50 | 4 |
| ccpd | ccpd_fn | 200 | 74.5% | 55.5% | 49 | 11 |
| ccpd | ccpd_rotate | 200 | 92.5% | 75.5% | 37 | 3 |
| ccpd | ccpd_weather | 200 | 98.5% | 82.0% | 34 | 1 |
| indian_real | one_row | 151 | 74.8% | 75.5% | 16 | 17 |
| indian_real | two_row | 3 | 33.3% | 100.0% | 0 | 2 |
| indian_semi | one_row | 686 | 100.0% | 97.1% | 20 | 0 |
| indian_semi | two_row | 472 | 100.0% | 98.9% | 5 | 0 |

## Whole pipeline (our detector finds the plate)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 40.5% | 11.0% | 63 | 4 |
| ccpd | ccpd_challenge | 200 | 61.5% | 30.0% | 68 | 5 |
| ccpd | ccpd_db | 200 | 53.5% | 39.0% | 38 | 9 |
| ccpd | ccpd_fn | 200 | 72.0% | 53.5% | 55 | 18 |
| ccpd | ccpd_rotate | 200 | 80.0% | 77.0% | 24 | 18 |
| ccpd | ccpd_weather | 200 | 98.0% | 83.5% | 32 | 3 |
| indian_real | one_row | 151 | 66.2% | 69.5% | 10 | 15 |
| indian_real | two_row | 3 | 0.0% | 66.7% | 0 | 2 |
| indian_semi | one_row | 686 | 95.8% | 97.5% | 15 | 27 |
| indian_semi | two_row | 472 | 97.0% | 97.5% | 6 | 8 |

## Combining the two readers (Indian sets)

Fallback: our read when it fits an Indian plate format, otherwise PaddleOCR's. Format: position-aware correction of each reader's text.

### Reading only (correct plate corners given)

| Test set | Plates | Ours | Ours + format | PaddleOCR | PaddleOCR + format | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| indian_semi | 1158 | 100.0% | 100.0% | 97.8% | 97.8% | 100.0% |
| indian_real | 154 | 74.0% | 77.3% | 76.0% | 84.4% | 81.8% |

### Whole pipeline (our detector finds the plate)

| Test set | Plates | Ours | Ours + format | PaddleOCR | PaddleOCR + format | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| indian_semi | 1158 | 96.3% | 96.4% | 97.5% | 97.7% | 98.4% |
| indian_real | 154 | 64.9% | 68.2% | 69.5% | 75.3% | 72.7% |
