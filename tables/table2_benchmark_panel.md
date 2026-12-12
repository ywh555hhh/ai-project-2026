**Benchmark panel and split summary**

The archived GPT-2 / Transformer-XL-style panel contains 200 architectures, split into disjoint development and final architecture sets. Restricted pairs use the same-width and total-parameter ratio rule $\min/\max \geq 0.90$. Pool counts are listed for the 10M/20M/30M/50M total-parameter caps. The final split holds out architectures within the same archive.

| Split | Architectures | Restricted pairs | Pools | Outcome |
|---|---|---|---|---|
| development | 100 | 180 | 24/65/83/96 | Validation PPL |
| final | 100 | 185 | 25/57/79/96 | Test PPL |

- Each architecture has one recorded outcome. Training seeds, tokens and hardware metadata are unavailable.
