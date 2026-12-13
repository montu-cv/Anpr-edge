# Our reader and PaddleOCR

## Reading only (correct plate corners given)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 40.5% | 13.0% | 59 | 4 |
| ccpd | ccpd_challenge | 200 | 61.0% | 32.0% | 66 | 8 |
| ccpd | ccpd_db | 200 | 63.0% | 37.5% | 54 | 3 |
| ccpd | ccpd_fn | 200 | 76.5% | 55.5% | 52 | 10 |
| ccpd | ccpd_rotate | 200 | 91.0% | 75.5% | 38 | 7 |
| ccpd | ccpd_weather | 200 | 99.5% | 82.0% | 36 | 1 |
| indian_real | one_row | 151 | 81.5% | 75.5% | 21 | 12 |
| indian_real | two_row | 3 | 66.7% | 100.0% | 0 | 1 |
| indian_semi | one_row | 686 | 100.0% | 97.1% | 20 | 0 |
| indian_semi | two_row | 472 | 99.8% | 98.9% | 5 | 1 |

## Whole pipeline (our detector finds the plate)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 40.5% | 11.0% | 61 | 2 |
| ccpd | ccpd_challenge | 200 | 59.0% | 30.0% | 65 | 7 |
| ccpd | ccpd_db | 200 | 55.0% | 39.0% | 40 | 8 |
| ccpd | ccpd_fn | 200 | 74.0% | 53.5% | 55 | 14 |
| ccpd | ccpd_rotate | 200 | 91.5% | 77.0% | 35 | 6 |
| ccpd | ccpd_weather | 200 | 99.5% | 83.5% | 33 | 1 |
| indian_real | one_row | 151 | 69.5% | 69.5% | 14 | 14 |
| indian_real | two_row | 3 | 0.0% | 66.7% | 0 | 2 |
| indian_semi | one_row | 686 | 99.1% | 97.5% | 16 | 5 |
| indian_semi | two_row | 472 | 98.5% | 97.5% | 8 | 3 |

## Combining the two readers (Indian sets)

Fallback: our read when it fits an Indian plate format, otherwise PaddleOCR's. Format: position-aware correction of each reader's text.

### Reading only (correct plate corners given)

| Test set | Plates | Ours | Ours + format | PaddleOCR | PaddleOCR + format | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| indian_semi | 1158 | 99.9% | 99.9% | 97.8% | 97.8% | 99.9% |
| indian_real | 154 | 81.2% | 81.2% | 76.0% | 84.4% | 84.4% |

### Whole pipeline (our detector finds the plate)

| Test set | Plates | Ours | Ours + format | PaddleOCR | PaddleOCR + format | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| indian_semi | 1158 | 98.9% | 99.0% | 97.5% | 97.7% | 99.2% |
| indian_real | 154 | 68.2% | 70.8% | 69.5% | 75.3% | 74.7% |
