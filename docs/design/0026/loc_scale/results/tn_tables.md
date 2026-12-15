| Bounds | Regime | R float64 | P float32 (nf, neg) | published float32 (nf, neg) | log_prob float32 |
|---|---|---|---|---|---|
| `low=0` | inside, scale ~ 1 | 4.3e-14 | 1.1e-06 (0, 0) | 4.9e-01 (20, 0) | 1.1e-06 |
| `low=0` | relative spread 0.01 | 1.3e-14 | 1.1e-06 (0, 0) | 1.1e+02 (2000, 0) | 5.7e-03 |
| `low=0` | relative spread 0.0001 | 2.3e-15 | 1.2e-06 (0, 0) | 5.5e-07 (1940, 0) | 2.5e+00 |
| `low=0` | relative spread 1e-06 | 2.1e-15 | 7.5e-07 (0, 0) | 5.3e-07 (1970, 0) | 2.2e+00 |
| `low=0` | far tail, |alpha| = 3 | 4.5e-14 | 1.1e-06 (0, 0) | 2.4e-01 (0, 0) | 1.8e-06 |
| `low=0` | far tail, |alpha| = 10 | 2.1e-15 | 1.1e-06 (0, 0) | nan (4000, 0) | 1.4e-05 |
| `low=0` | far tail, |alpha| = 30 | 2.6e-15 | 8.9e-07 (0, 0) | nan (4000, 0) | 8.4e-05 |
| `low=0` | far tail, |alpha| = 100 | 2.4e-15 | 9.1e-07 (0, 0) | nan (4000, 0) | 1.1e-03 |
| `low=0` | far tail, |alpha| = 1000 | 2.4e-15 | 1.1e-06 (0, 0) | nan (4000, 0) | 7.0e-02 |
| `low=0` | far tail, |alpha| = 10000 | 2.7e-15 | 9.2e-07 (0, 0) | nan (4000, 0) | 1.1e+01 |
| `high=0` | inside, scale ~ 1 | 3.2e-14 | 1.5e-06 (0, 0) | 1.9e+02 (20, 8) | 1.4e-06 |
| `high=0` | relative spread 0.01 | 2.7e-14 | 1.3e-06 (0, 0) | 5.5e-02 (1830, 0) | 1.1e-02 |
| `high=0` | relative spread 0.0001 | 2.3e-15 | 9.1e-07 (0, 0) | 6.6e-07 (2060, 0) | 2.4e+00 |
| `high=0` | relative spread 1e-06 | 2.4e-15 | 6.3e-07 (0, 0) | 4.7e-07 (2030, 0) | 1.3e+00 |
| `high=0` | far tail, |alpha| = 3 | 4.5e-14 | 1.1e-06 (0, 0) | 6.6e-02 (0, 0) | 1.8e-06 |
| `high=0` | far tail, |alpha| = 10 | 2.1e-15 | 1.4e-06 (0, 0) | nan (4000, 0) | 1.6e-05 |
| `high=0` | far tail, |alpha| = 30 | 2.6e-15 | 8.9e-07 (0, 0) | nan (4000, 0) | 7.2e-05 |
| `high=0` | far tail, |alpha| = 100 | 2.2e-15 | 1.0e-06 (0, 0) | nan (4000, 0) | 1.1e-03 |
| `high=0` | far tail, |alpha| = 1000 | 2.4e-15 | 8.7e-07 (0, 0) | nan (4000, 0) | 7.0e-02 |
| `high=0` | far tail, |alpha| = 10000 | 2.7e-15 | 7.8e-07 (0, 0) | nan (4000, 0) | 1.1e+01 |
| `[0, 1]` | inside, scale ~ 1 | 2.5e-14 | 9.9e-07 (0, 0) | 1.5e+02 (11, 0) | 1.6e-06 |
| `[0, 1]` | relative spread 0.01 | 1.6e-14 | 1.1e-06 (0, 0) | 1.3e+02 (2783, 0) | 3.3e-03 |
| `[0, 1]` | relative spread 0.0001 | 2.3e-15 | 1.2e-06 (0, 0) | 5.5e-07 (2772, 0) | 1.6e+00 |
| `[0, 1]` | relative spread 1e-06 | 2.1e-15 | 7.5e-07 (0, 0) | 5.3e-07 (2849, 0) | 9.7e-01 |
| `[0, 1]` | far tail, |alpha| = 3 | 4.8e-14 | 1.5e-06 (0, 0) | 1.3e+02 (0, 98) | 4.3e-06 |
| `[0, 1]` | far tail, |alpha| = 10 | 2.7e-15 | 1.2e-06 (0, 0) | nan (4400, 0) | 1.6e-05 |
| `[0, 1]` | far tail, |alpha| = 30 | 2.6e-15 | 1.1e-06 (0, 0) | nan (4400, 0) | 6.9e-05 |
| `[0, 1]` | far tail, |alpha| = 100 | 1.9e-15 | 9.2e-07 (0, 0) | nan (4400, 0) | 8.3e-04 |
| `[0, 1]` | far tail, |alpha| = 1000 | 2.1e-15 | 9.3e-07 (0, 0) | nan (4400, 0) | 7.2e-02 |
| `[0, 1]` | far tail, |alpha| = 10000 | 2.7e-15 | 9.1e-07 (0, 0) | nan (4400, 0) | 8.9e+00 |
| `[0, 1]` | narrow interval, width/scale 0.01 | 2.0e-15 | 9.6e-07 (0, 0) | 9.7e+05 (33, 1269) | 5.9e-05 |
| `[0, 1]` | narrow interval, width/scale 0.0001 | 1.5e-15 | 9.2e-07 (0, 0) | 3.8e+10 (308, 1868) | 9.8e-03 |
| `[0, 1]` | narrow interval, width/scale 1e-06 | 1.8e-15 | 9.2e-07 (0, 0) | 2.3e+14 (1111, 1452) | 6.1e-01 |

| Bounds | Regime | grads nf f32/f64 | grads f32 vs f64 | dy f64 vs 2F-1 | dy f32 vs 2F-1 |
|---|---|---|---|---|---|
| `low=0` | inside, scale ~ 1 | 0/0 | 1.7e-04 | 4.0e-15 | 3.2e-07 |
| `low=0` | relative spread 0.01 | 0/0 | 1.9e-04 | 3.3e-15 | 4.4e-07 |
| `low=0` | relative spread 0.0001 | 0/0 | 2.2e-04 | 4.1e-15 | 2.4e-07 |
| `low=0` | relative spread 1e-06 | 0/0 | 1.5e-04 | 4.0e-15 | 2.1e-07 |
| `low=0` | far tail, |alpha| = 3 | 0/0 | 2.3e-04 | 3.6e-15 | 3.8e-07 |
| `low=0` | far tail, |alpha| = 10 | 0/0 | 2.0e-04 | 7.8e-16 | 3.8e-07 |
| `low=0` | far tail, |alpha| = 30 | 0/0 | 2.5e-04 | 1.0e-15 | 3.8e-07 |
| `low=0` | far tail, |alpha| = 100 | 0/0 | 2.3e-04 | 8.9e-16 | 3.3e-07 |
| `low=0` | far tail, |alpha| = 1000 | 0/0 | 2.1e-04 | 8.9e-16 | 3.2e-07 |
| `low=0` | far tail, |alpha| = 10000 | 0/0 | 1.9e-04 | 8.9e-16 | 2.3e-07 |
| `high=0` | inside, scale ~ 1 | 0/0 | 1.7e-04 | 4.0e-15 | 2.7e-07 |
| `high=0` | relative spread 0.01 | 0/0 | 2.0e-04 | 4.6e-15 | 3.2e-07 |
| `high=0` | relative spread 0.0001 | 0/0 | 1.6e-04 | 3.3e-15 | 3.1e-07 |
| `high=0` | relative spread 1e-06 | 0/0 | 1.7e-04 | 3.7e-15 | 2.6e-07 |
| `high=0` | far tail, |alpha| = 3 | 0/0 | 2.3e-04 | 3.6e-15 | 3.8e-07 |
| `high=0` | far tail, |alpha| = 10 | 0/0 | 2.0e-04 | 5.6e-16 | 3.8e-07 |
| `high=0` | far tail, |alpha| = 30 | 0/0 | 2.5e-04 | 5.6e-16 | 3.8e-07 |
| `high=0` | far tail, |alpha| = 100 | 0/0 | 2.3e-04 | 7.8e-16 | 3.3e-07 |
| `high=0` | far tail, |alpha| = 1000 | 0/0 | 2.1e-04 | 8.9e-16 | 2.8e-07 |
| `high=0` | far tail, |alpha| = 10000 | 0/0 | 1.9e-04 | 6.7e-16 | 2.1e-07 |
| `[0, 1]` | inside, scale ~ 1 | 0/0 | 1.8e-04 | 4.9e-15 | 3.6e-07 |
| `[0, 1]` | relative spread 0.01 | 0/0 | 1.9e-04 | 3.3e-15 | 4.4e-07 |
| `[0, 1]` | relative spread 0.0001 | 0/0 | 2.2e-04 | 2.6e-15 | 2.4e-07 |
| `[0, 1]` | relative spread 1e-06 | 0/0 | 1.5e-04 | 4.0e-15 | 2.1e-07 |
| `[0, 1]` | far tail, |alpha| = 3 | 0/0 | 2.4e-04 | 3.3e-15 | 3.6e-07 |
| `[0, 1]` | far tail, |alpha| = 10 | 0/0 | 2.1e-04 | 6.7e-16 | 3.8e-07 |
| `[0, 1]` | far tail, |alpha| = 30 | 0/0 | 1.8e-04 | 7.8e-16 | 3.5e-07 |
| `[0, 1]` | far tail, |alpha| = 100 | 0/0 | 2.7e-04 | 7.8e-16 | 3.8e-07 |
| `[0, 1]` | far tail, |alpha| = 1000 | 0/0 | 2.1e-04 | 1.0e-15 | 2.6e-07 |
| `[0, 1]` | far tail, |alpha| = 10000 | 0/0 | 1.8e-04 | 1.0e-15 | 1.8e-07 |
| `[0, 1]` | narrow interval, width/scale 0.01 | 0/0 | 1.7e-04 | 6.7e-16 | 3.2e-07 |
| `[0, 1]` | narrow interval, width/scale 0.0001 | 0/0 | 2.1e-04 | 6.7e-16 | 3.6e-07 |
| `[0, 1]` | narrow interval, width/scale 1e-06 | 0/0 | 2.5e-04 | 5.6e-16 | 3.8e-07 |
