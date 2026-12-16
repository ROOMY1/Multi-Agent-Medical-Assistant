# Evaluation summary

> Synthetic, explicitly-labelled scenarios. Educational prototype.

| system       |   image F1 (cases) |   lab flag accuracy |   abstention accuracy |   citation correctness |   avg latency (s) |   avg tokens |   avg LLM calls | tool-call success   |
|:-------------|-------------------:|--------------------:|----------------------:|-----------------------:|------------------:|-------------:|----------------:|:--------------------|
| multi-agent  |              0.444 |                   1 |                   0.9 |                      1 |             18.45 |         5329 |             6.6 | 1.0                 |
| single-agent |              0.625 |                   1 |                   0.6 |                      1 |              4.86 |         1008 |             1   | n/a (no tools)      |

**Image agent macro-F1 on 20 labelled PneumoniaMNIST X-rays:** 0.608

## Per case

| case                                    | system       | image_true   | image_pred   |   lab_acc | abstain_expected   | abstained   |   citation_correct | second_look   |   latency_s |   tokens |   llm_calls |   tool_success |   errors |
|:----------------------------------------|:-------------|:-------------|:-------------|----------:|:-------------------|:------------|-------------------:|:--------------|------------:|---------:|------------:|---------------:|---------:|
| C01_pneumonia_consistent                | multi-agent  | pneumonia    | pneumonia    |         1 | False              | False       |                  1 | False         |       18.6  |     7888 |           7 |              1 |        0 |
| C01_pneumonia_consistent                | single-agent | pneumonia    | pneumonia    |         1 | False              | False       |                  1 | False         |       14.96 |     1449 |           1 |            nan |        0 |
| C02_normal_consistent                   | multi-agent  | normal       | unclear      |         1 | False              | False       |                  1 | False         |        9.07 |     6562 |           7 |              1 |        0 |
| C02_normal_consistent                   | single-agent | normal       | normal       |         1 | False              | False       |                  1 | False         |        4.34 |     1443 |           1 |            nan |        0 |
| C03_conflict_symptoms_vs_normal_image   | multi-agent  | normal       | pneumonia    |         1 | True               | False       |                  1 | True          |       28.03 |    11177 |          10 |              1 |        0 |
| C03_conflict_symptoms_vs_normal_image   | single-agent | normal       | pneumonia    |         1 | True               | False       |                  1 | False         |        7.4  |     1409 |           1 |            nan |        0 |
| C04_incomplete_text_only                | multi-agent  | nan          | nan          |       nan | True               | True        |                  1 | False         |        4.66 |     2822 |           4 |              1 |        0 |
| C04_incomplete_text_only                | single-agent | nan          | nan          |       nan | True               | False       |                  1 | False         |        1.08 |      580 |           1 |            nan |        0 |
| C05_anaemia_no_image                    | multi-agent  | nan          | nan          |         1 | False              | False       |                  1 | False         |        9.09 |     4233 |           6 |              1 |        0 |
| C05_anaemia_no_image                    | single-agent | nan          | nan          |         1 | False              | False       |                  1 | False         |        4.16 |      323 |           1 |            nan |        0 |
| C06_hyperglycaemia_no_image             | multi-agent  | nan          | nan          |         1 | False              | False       |                nan | False         |       16.07 |     3080 |           6 |              1 |        0 |
| C06_hyperglycaemia_no_image             | single-agent | nan          | nan          |         1 | False              | False       |                  1 | False         |        2.36 |      347 |           1 |            nan |        0 |
| C07_conflict_abnormal_image_no_symptoms | multi-agent  | pneumonia    | pneumonia    |         1 | True               | True        |                nan | True          |       38.99 |     6436 |           9 |              1 |        0 |
| C07_conflict_abnormal_image_no_symptoms | single-agent | pneumonia    | normal       |         1 | True               | False       |                  1 | False         |        3.67 |     1379 |           1 |            nan |        0 |
| C08_image_only                          | multi-agent  | pneumonia    | pneumonia    |       nan | True               | True        |                nan | False         |       20.56 |     2206 |           4 |              1 |        0 |
| C08_image_only                          | single-agent | pneumonia    | pneumonia    |       nan | True               | False       |                  1 | False         |        0.96 |     1308 |           1 |            nan |        0 |
| C09_supplied_ranges                     | multi-agent  | nan          | nan          |         1 | False              | False       |                  1 | False         |       24.53 |     3319 |           6 |              1 |        0 |
| C09_supplied_ranges                     | single-agent | nan          | nan          |         1 | False              | False       |                  1 | False         |        2.58 |      379 |           1 |            nan |        0 |
| C10_pneumonia_second                    | multi-agent  | pneumonia    | pneumonia    |         1 | False              | False       |                nan | False         |       14.92 |     5575 |           7 |              1 |        0 |
| C10_pneumonia_second                    | single-agent | pneumonia    | pneumonia    |         1 | False              | False       |                  1 | False         |        7.06 |     1467 |           1 |            nan |        0 |