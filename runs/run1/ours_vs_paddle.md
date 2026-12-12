# Our reader and PaddleOCR

## Reading only (correct plate corners given)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 47.0% | 13.0% | 73 | 5 |
| ccpd | ccpd_challenge | 200 | 67.5% | 32.0% | 75 | 4 |
| ccpd | ccpd_db | 200 | 57.0% | 37.5% | 47 | 8 |
| ccpd | ccpd_fn | 200 | 77.5% | 55.5% | 55 | 11 |
| ccpd | ccpd_rotate | 200 | 90.5% | 75.5% | 36 | 6 |
| ccpd | ccpd_weather | 200 | 99.0% | 82.0% | 36 | 2 |
| dcl | one_row | 14 | 7.1% | 78.6% | 0 | 10 |
| dcl | two_row | 11 | 18.2% | 54.5% | 0 | 4 |
| indian_semi | one_row | 686 | 100.0% | 97.1% | 20 | 0 |
| indian_semi | two_row | 472 | 100.0% | 98.9% | 5 | 0 |

## Whole pipeline (our detector finds the plate)

| Test set | Group | Plates | Ours | PaddleOCR | Only ours right | Only PaddleOCR right |
|---|---|---:|---:|---:|---:|---:|
| ccpd | ccpd_blur | 200 | 43.5% | 12.5% | 65 | 3 |
| ccpd | ccpd_challenge | 200 | 65.5% | 29.5% | 73 | 1 |
| ccpd | ccpd_db | 200 | 58.0% | 35.5% | 50 | 5 |
| ccpd | ccpd_fn | 200 | 77.0% | 59.5% | 47 | 12 |
| ccpd | ccpd_rotate | 200 | 83.0% | 71.0% | 36 | 12 |
| ccpd | ccpd_weather | 200 | 98.5% | 82.5% | 35 | 3 |
| dcl | one_row | 14 | 7.1% | 35.7% | 0 | 4 |
| dcl | two_row | 11 | 9.1% | 27.3% | 0 | 2 |
| indian_semi | one_row | 686 | 98.1% | 96.9% | 18 | 10 |
| indian_semi | two_row | 472 | 99.6% | 98.3% | 6 | 0 |
