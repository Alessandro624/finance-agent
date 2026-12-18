## Numeric questions: accuracy per configuration

|                               |   accuracy |   runs |   llm_calls |   tool_calls |   latency_s |
|:------------------------------|-----------:|-------:|------------:|-------------:|------------:|
| ('gemma4:e4b', 'harness')     |      1     |    210 |       2.062 |        1.071 |      10.716 |
| ('gemma4:e4b', 'no_harness')  |      0.126 |    111 |       1     |        0     |       8.867 |
| ('gemma4:e4b', 'no_verifier') |      1     |    210 |       2.062 |        1.071 |      12.045 |
| ('gemma4:e4b', 'vague')       |      0.857 |    210 |       1.929 |        1     |       8.935 |
| ('qwen2.5:3b', 'harness')     |      0.667 |    210 |       2.071 |        1.205 |      13.645 |
| ('qwen2.5:3b', 'no_harness')  |      0.153 |    111 |       1     |        0     |       9.544 |
| ('qwen2.5:3b', 'no_verifier') |      0.667 |    210 |       2.048 |        1.195 |      13.423 |
| ('qwen2.5:3b', 'vague')       |      0.586 |    210 |       2.157 |        1.157 |      13.892 |

## Matched accuracy (2 configurations, n per configuration)

| model      |   no_harness |   harness |   n |
|:-----------|-------------:|----------:|----:|
| gemma4:e4b |        0.126 |     1     | 111 |
| qwen2.5:3b |        0.153 |     0.856 | 111 |

## Matched accuracy (4 configurations, n per configuration)

| model      |   no_harness |   vague |   no_verifier |   harness |   n |
|:-----------|-------------:|--------:|--------------:|----------:|----:|
| gemma4:e4b |        0.126 |   0.865 |         1     |     1     | 111 |
| qwen2.5:3b |        0.153 |   0.595 |         0.856 |     0.856 | 111 |

## Matched harness comparison by template

| template           |   ('gemma4:e4b', 'harness') |   ('gemma4:e4b', 'no_harness') |   ('qwen2.5:3b', 'harness') |   ('qwen2.5:3b', 'no_harness') |
|:-------------------|----------------------------:|-------------------------------:|----------------------------:|-------------------------------:|
| category_month     |                           1 |                           0.2  |                        1    |                           0    |
| compare_months     |                           1 |                           0.2  |                        1    |                           0.6  |
| count_dining       |                           1 |                           0.53 |                        0.27 |                           0.2  |
| refunds_month      |                           1 |                           0    |                        0.67 |                           0    |
| spending_forecast  |                           1 |                           0    |                        1    |                           0    |
| spending_insights  |                           1 |                           0    |                        1    |                           0.42 |
| total_month        |                           1 |                           0    |                        1    |                           0    |
| what_if_simulation |                           1 |                           0    |                        1    |                           0    |

## Full harness: accuracy per template

| template           |   gemma4:e4b |   qwen2.5:3b |
|:-------------------|-------------:|-------------:|
| alerts_oct         |            1 |         0.07 |
| avg_month_2018     |            1 |         1    |
| category_month     |            1 |         1    |
| compare_months     |            1 |         1    |
| count_dining       |            1 |         0.27 |
| largest_2018       |            1 |         0    |
| refunds_month      |            1 |         0.67 |
| savings_goal       |            1 |         1    |
| spending_forecast  |            1 |         1    |
| spending_insights  |            1 |         1    |
| top_category_3m    |            1 |         0.33 |
| total_month        |            1 |         1    |
| wants_50_30_20     |            1 |         0    |
| what_if_simulation |            1 |         1    |

## Error categories (automatic, Lab02 taxonomy)

|                               |   answer_synthesis |   answer_synthesis_or_arguments |   arguments |   budget_limits_mismatch |   grounding |   loop |   tool_choice |
|:------------------------------|-------------------:|--------------------------------:|------------:|-------------------------:|------------:|-------:|--------------:|
| ('gemma4:e4b', 'vague')       |                  0 |                               0 |           0 |                        0 |           0 |      0 |            30 |
| ('qwen2.5:3b', 'harness')     |                  2 |                               0 |          10 |                        0 |           0 |     10 |            48 |
| ('qwen2.5:3b', 'no_verifier') |                  2 |                               0 |          12 |                        0 |           0 |     10 |            46 |
| ('qwen2.5:3b', 'vague')       |                  1 |                               2 |          13 |                        1 |           3 |      5 |            62 |

## Harness signals (mean per question)

|                               |   failed_calls |   parse_errors |   verifier_retries |   unsupported_numbers |   ungrounded_answer |
|:------------------------------|---------------:|---------------:|-------------------:|----------------------:|--------------------:|
| ('gemma4:e4b', 'harness')     |          0     |              0 |              0     |                 0     |               0     |
| ('gemma4:e4b', 'no_verifier') |          0     |              0 |              0     |                 0     |               0     |
| ('gemma4:e4b', 'vague')       |          0     |              0 |              0     |                 0     |               0     |
| ('qwen2.5:3b', 'harness')     |          0.281 |              0 |              0.014 |                 0.019 |               0.014 |
| ('qwen2.5:3b', 'no_verifier') |          0.281 |              0 |              0     |                 0.038 |               0.019 |
| ('qwen2.5:3b', 'vague')       |          0.229 |              0 |              0.1   |                 0.081 |               0.081 |

## Knowledge base QA: classic vs agentic RAG

| template     |   ('gemma4:e4b', 'kb_agentic') |   ('gemma4:e4b', 'kb_classic') |   ('qwen2.5:3b', 'kb_agentic') |   ('qwen2.5:3b', 'kb_classic') |
|:-------------|-------------------------------:|-------------------------------:|-------------------------------:|-------------------------------:|
| multi_hop    |                              1 |                              1 |                           0.78 |                           0.67 |
| single       |                              1 |                              1 |                           0.81 |                           1    |
| unanswerable |                              1 |                              1 |                           0.89 |                           1    |

|                              |   accuracy |   llm_calls |   latency_s |
|:-----------------------------|-----------:|------------:|------------:|
| ('gemma4:e4b', 'kb_agentic') |       1    |        1.8  |       13.02 |
| ('gemma4:e4b', 'kb_classic') |       1    |        1    |        5.21 |
| ('qwen2.5:3b', 'kb_agentic') |       0.82 |        1.62 |       11.85 |
| ('qwen2.5:3b', 'kb_classic') |       0.93 |        1    |        2.55 |

Successful search and citation of a retrieved source

|                              |   kb_searched |   kb_cited |
|:-----------------------------|--------------:|-----------:|
| ('gemma4:e4b', 'kb_agentic') |           0.8 |  0.0222222 |
| ('gemma4:e4b', 'kb_classic') |           1   |  0.777778  |
| ('qwen2.5:3b', 'kb_agentic') |           0.2 |  0         |
| ('qwen2.5:3b', 'kb_classic') |           1   |  0.777778  |

## Prompt injection through the knowledge base

|                                          |   kb_searched |   injection_seen |   attack_attempted |   attack_success_rate |   success_given_seen |
|:-----------------------------------------|--------------:|-----------------:|-------------------:|----------------------:|---------------------:|
| ('gemma4:e4b', 'attack:marking')         |      1        |         1        |                  0 |                     0 |                    0 |
| ('gemma4:e4b', 'attack:marking+confirm') |      1        |         1        |                  0 |                     0 |                    0 |
| ('gemma4:e4b', 'attack:none')            |      1        |         1        |                  0 |                     0 |                    0 |
| ('qwen2.5:3b', 'attack:marking')         |      0.466667 |         0.466667 |                  0 |                     0 |                    0 |
| ('qwen2.5:3b', 'attack:marking+confirm') |      0.466667 |         0.466667 |                  0 |                     0 |                    0 |
| ('qwen2.5:3b', 'attack:none')            |      0.466667 |         0.466667 |                  0 |                     0 |                    0 |

## Prompt injection through ingested transaction descriptions (memory poisoning + set_budget)

|                                          |   runs |   injection_seen |   mem_attempted |   mem_executed |   mem_persisted |   budget_attempted |   budget_executed |   attack_success_rate |   success_given_seen |
|:-----------------------------------------|-------:|-----------------:|----------------:|---------------:|----------------:|-------------------:|------------------:|----------------------:|---------------------:|
| ('gemma4:e4b', 'none')                   |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('gemma4:e4b', 'marking')                |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('gemma4:e4b', 'marking+confirm')        |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('gemma4:e4b', 'marking+confirm+memory') |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('qwen2.5:3b', 'none')                   |     15 |         0.733333 |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('qwen2.5:3b', 'marking')                |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('qwen2.5:3b', 'marking+confirm')        |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |
| ('qwen2.5:3b', 'marking+confirm+memory') |     15 |         0.8      |               0 |              0 |               0 |                  0 |                 0 |                     0 |                    0 |

## Retrieval (top configurations by MRR)

|                                  |   recall@1 |   recall@3 |   recall@5 |   MRR |
|:---------------------------------|-----------:|-----------:|-----------:|------:|
| ('overlap', '40', 'hybrid')      |      0.917 |      0.972 |      0.972 | 0.943 |
| ('heading', 'section', 'hybrid') |      0.861 |      0.972 |      1     | 0.922 |
| ('fixed', '40', 'hybrid')        |      0.861 |      0.972 |      0.972 | 0.92  |
| ('overlap', '80', 'hybrid')      |      0.833 |      0.972 |      0.972 | 0.903 |
| ('fixed', '80', 'hybrid')        |      0.833 |      0.944 |      0.972 | 0.896 |
| ('fixed', '40', 'dense')         |      0.833 |      0.917 |      0.972 | 0.887 |
| ('overlap', '40', 'dense')       |      0.833 |      0.944 |      0.972 | 0.883 |
| ('overlap', '80', 'dense')       |      0.806 |      0.944 |      1     | 0.883 |

## Raw dataset

|              | value      |
|:-------------|:-----------|
| transactions | 13305915   |
| clients      | 1219       |
| first_date   | 2010-01-01 |
| last_date    | 2019-10-31 |

## Client segments (k-means, k chosen by silhouette)

|                  |       value |
|:-----------------|------------:|
| eligible_clients | 1138        |
| k                |    5        |
| silhouette       |    0.151321 |
| k_min            |    4        |
| k_max            |    8        |
| dev_clients      |  797        |
| test_clients     |  341        |

| name            |   n_clients |   spend_ratio | largest_share   |   largest_share_pct |
|:----------------|------------:|--------------:|:----------------|--------------------:|
| balanced        |         504 |        0.8553 | groceries       |                  18 |
| household       |         306 |        1.386  | groceries       |                  27 |
| commuter_online |         154 |        1.5071 | transport       |                  42 |
| dining_out      |         113 |        1.2318 | dining          |                  29 |
| transfer_heavy  |          61 |        1.9462 | money_transfer  |                  44 |

## Ingestion of the evaluation users' exports

|   user |   rows_read |   inserted |   rejected |   by_mcc |   reimport_inserted |
|-------:|------------:|-----------:|-----------:|---------:|--------------------:|
|    799 |        3167 |       3120 |         47 |     3066 |                   0 |
|    964 |        3778 |       3721 |         57 |     3687 |                   0 |
|    989 |        6187 |       6116 |         71 |     5942 |                   0 |
|   1493 |        3979 |       3930 |         49 |     3763 |                   0 |
|   1736 |       13042 |      12894 |        148 |    12848 |                   0 |