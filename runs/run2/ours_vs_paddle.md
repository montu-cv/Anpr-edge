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
| dcl | one_row | 14 | 42.9% | 78.6% | 0 | 5 |
| dcl | two_row | 11 | 36.4% | 54.5% | 1 | 3 |
| indian_real | one_row | 151 | 74.8% | 75.5% | 16 | 17 |
| indian_real | two_row | 3 | 33.3% | 100.0% | 0 | 2 |
| indian_semi | one_row | 686 | 100.0% | 97.1% | 20 | 0 |
| indian_semi | two_row | 472 | 100.0% | 98.9% | 5 | 0 |

## Whole pipeline (our detector finds the plate)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 40.0% | 12.0% | 64 | 8 |
| ccpd | ccpd_challenge | 200 | 63.0% | 28.5% | 74 | 5 |
| ccpd | ccpd_db | 200 | 56.5% | 39.0% | 40 | 5 |
| ccpd | ccpd_fn | 200 | 77.0% | 54.5% | 56 | 11 |
| ccpd | ccpd_rotate | 200 | 81.5% | 74.5% | 30 | 16 |
| ccpd | ccpd_weather | 200 | 98.5% | 84.0% | 30 | 1 |
| dcl | one_row | 14 | 21.4% | 35.7% | 1 | 3 |
| dcl | two_row | 11 | 18.2% | 27.3% | 0 | 1 |
| indian_real | one_row | 151 | 64.9% | 68.9% | 13 | 19 |
| indian_real | two_row | 3 | 0.0% | 33.3% | 0 | 1 |
| indian_semi | one_row | 686 | 96.8% | 97.5% | 15 | 20 |
| indian_semi | two_row | 472 | 98.1% | 98.5% | 4 | 6 |
