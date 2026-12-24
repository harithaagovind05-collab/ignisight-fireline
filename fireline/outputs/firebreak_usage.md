# Firebreak usage

## 5-seed run files: `unit_actions`

| strategy | seeds with a firebreak action | total actions | total firebreak actions |
|---|---:|---:|---:|
| none | none | 0 | 0 |
| nearest | none | 1596 | 0 |
| risk | none | 1514 | 0 |
| risk_firebreak | none | 1487 | 0 |

## 30-seed engine orders

Source: `fireline/outputs/audit_30.json`.

| strategy | suppress | firebreak | hold | total engine orders |
|---|---:|---:|---:|---:|
| none | 0 | 0 | 0 | 0 |
| nearest | 21492 | 0 | 0 | 21492 |
| risk | 5681 | 0 | 12781 | 18462 |
| risk_firebreak | 5584 | 6 | 12878 | 18468 |

## Risk vs risk_firebreak: 5 seeds

| seed | risk | risk_firebreak | equal |
|---:|---:|---:|:---:|
| 7 | 3127 | 3128 | no |
| 13 | 2933 | 2933 | yes |
| 21 | 3119 | 3119 | yes |
| 42 | 3096 | 3096 | yes |
| 99 | 187 | 187 | yes |

## Risk vs risk_firebreak: 30 seeds

| seed | risk | risk_firebreak | equal |
|---:|---:|---:|:---:|
| 7 | 3127 | 3128 | no |
| 13 | 2933 | 2933 | yes |
| 21 | 3119 | 3119 | yes |
| 42 | 3096 | 3096 | yes |
| 99 | 187 | 187 | yes |
| 100 | 3144 | 3144 | yes |
| 101 | 3164 | 3164 | yes |
| 102 | 2990 | 2990 | yes |
| 103 | 3318 | 3318 | yes |
| 104 | 3151 | 3152 | no |
| 105 | 54 | 54 | yes |
| 106 | 3171 | 3171 | yes |
| 107 | 3166 | 3166 | yes |
| 108 | 3167 | 3167 | yes |
| 109 | 3211 | 3211 | yes |
| 110 | 2766 | 2766 | yes |
| 111 | 3216 | 3216 | yes |
| 112 | 3159 | 3159 | yes |
| 113 | 3233 | 3233 | yes |
| 114 | 3085 | 3085 | yes |
| 115 | 3180 | 3180 | yes |
| 116 | 3205 | 3205 | yes |
| 117 | 3182 | 3182 | yes |
| 118 | 3246 | 3246 | yes |
| 119 | 3175 | 3175 | yes |
| 120 | 3243 | 3243 | yes |
| 121 | 3240 | 3240 | yes |
| 122 | 3105 | 3105 | yes |
| 123 | 3091 | 3091 | yes |
| 124 | 3222 | 3222 | yes |

## Note

The 5-seed run files contain no firebreak action in `unit_actions` for any strategy. In the 30-seed engine orders, only `risk_firebreak` gives firebreak orders (6 total), and most of its firebreak requests are rejected as invalid targets. `risk` and `risk_firebreak` give the same burned-cell count in 28 of 30 seeds. They differ by one cell on seeds 7 and 104. The 30-seed mean for `risk_firebreak` is 2944.93 cells, and the mean for `risk` is 2944.87 cells, so `risk_firebreak` is 0.07 cells worse. This is a known limitation. No tuning was done.
