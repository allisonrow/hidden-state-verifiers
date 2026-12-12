# Main evaluation tables

Frozen main evaluation.

## hypotheses

| Configuration | Hypothesis | Question | Verdict | Estimate [95% CI] |
|---|---|---|---|---|
| qwen3-4b-nonthinking | H1 | ranking on held-out MATH subjects | beats | +0.064 [+0.037, +0.090] |
| qwen3-4b-nonthinking | H2 | ranking on ZebraLogic, MATH-trained | beats | +0.066 [+0.027, +0.104] |
| qwen3-4b-nonthinking | H3 MATH | best-of-8 selection on MATH against all four baselines | refuted | weakest: vs majority -0.043 [-0.066, -0.021] |
| qwen3-4b-nonthinking | H3 ZebraLogic | best-of-8 selection on ZebraLogic against all four baselines | refuted | weakest: vs majority -0.084 [-0.119, -0.050] |
| qwen3-4b-nonthinking | MathArena (reported apart from H1) |  | beats | +0.183 [+0.059, +0.332] |
| qwen3-1.7b-nonthinking | H1 | ranking on held-out MATH subjects | beats | +0.063 [+0.035, +0.091] |
| qwen3-1.7b-nonthinking | H2 | ranking on ZebraLogic, MATH-trained | inconclusive | -0.100 [-0.252, +0.017] |
| qwen3-1.7b-nonthinking | H3 MATH | best-of-8 selection on MATH against all four baselines | refuted | weakest: vs majority -0.057 [-0.085, -0.030] |
| qwen3-1.7b-nonthinking | H3 ZebraLogic | best-of-8 selection on ZebraLogic against all four baselines | refuted | weakest: vs majority -0.019 [-0.038, -0.004] |
| qwen3-1.7b-thinking | H1 | ranking on held-out MATH subjects | beats | +0.099 [+0.062, +0.140] |
| qwen3-1.7b-thinking | H2 | ranking on ZebraLogic, MATH-trained | inconclusive | +0.006 [+0.000, +0.014] |
| qwen3-1.7b-thinking | H3 MATH | best-of-8 selection on MATH against all four baselines | inconclusive | weakest: vs majority -0.029 [-0.100, +0.043] |
| qwen3-1.7b-thinking | H3 ZebraLogic | best-of-8 selection on ZebraLogic against all four baselines | refuted | weakest: vs majority -0.014 [-0.069, +0.029] |

## ranking

| Configuration | Role | Evaluation | Problems | Mixed | Residual | Control | Difference [95% CI] | Verdict |
|---|---|---|---|---|---|---|---|---|
| qwen3-4b-nonthinking | primary | MATH, held-out subject | 861 | 367 | 0.661 | 0.597 | +0.064 [+0.037, +0.090] | beats |
| qwen3-4b-nonthinking | primary | MATH, familiar subject | 861 | 367 | 0.660 | 0.588 | +0.072 [+0.046, +0.098] | beats |
| qwen3-4b-nonthinking | primary | ZebraLogic, MATH-trained | 440 | 214 | 0.622 | 0.557 | +0.066 [+0.027, +0.104] | beats |
| qwen3-4b-nonthinking | primary | ZebraLogic, logic-trained | 440 | 214 | 0.719 | 0.649 | +0.069 [+0.042, +0.097] | beats |
| qwen3-4b-nonthinking | primary | MathArena, MATH-trained | 70 | 12 | 0.823 | 0.640 | +0.183 [+0.059, +0.332] | beats |
| qwen3-4b-nonthinking | primary | MATH held-out, no truncated or unparsable outputs | 861 | 360 | 0.646 | 0.576 | +0.070 [+0.039, +0.102] | beats |
| qwen3-4b-nonthinking | primary | MATH held-out, original problems, 8,192-token cap | 280 | 122 | 0.684 | 0.624 | +0.060 [+0.017, +0.103] | beats |
| qwen3-4b-nonthinking | primary | MATH held-out, added problems, 16,384-token cap | 581 | 245 | 0.651 | 0.586 | +0.065 [+0.032, +0.097] | beats |
| qwen3-1.7b-nonthinking | primary | MATH, held-out subject | 861 | 449 | 0.664 | 0.601 | +0.063 [+0.035, +0.091] | beats |
| qwen3-1.7b-nonthinking | primary | MATH, familiar subject | 861 | 449 | 0.671 | 0.598 | +0.073 [+0.047, +0.100] | beats |
| qwen3-1.7b-nonthinking | primary | ZebraLogic, MATH-trained | 260 | 17 | 0.423 | 0.522 | -0.100 [-0.252, +0.017] | inconclusive |
| qwen3-1.7b-nonthinking | primary | ZebraLogic, logic-trained | 260 | 17 | 0.637 | 0.739 | -0.102 [-0.321, +0.112] | inconclusive |
| qwen3-1.7b-nonthinking | primary | MATH held-out, no truncated or unparsable outputs | 861 | 446 | 0.661 | 0.598 | +0.062 [+0.035, +0.090] | beats |
| qwen3-1.7b-nonthinking | primary | MATH held-out, original problems | 210 | 110 | 0.649 | 0.596 | +0.053 [+0.003, +0.103] | inconclusive |
| qwen3-1.7b-nonthinking | primary | MATH held-out, added problems | 651 | 339 | 0.668 | 0.602 | +0.067 [+0.033, +0.100] | beats |
| qwen3-1.7b-thinking | primary | MATH, held-out subject | 70 | 24 | 0.580 | 0.481 | +0.099 [+0.062, +0.140] | beats |
| qwen3-1.7b-thinking | primary | MATH, familiar subject | 70 | 24 | 0.582 | 0.576 | +0.006 [-0.028, +0.049] | inconclusive |
| qwen3-1.7b-thinking | primary | ZebraLogic, MATH-trained | 70 | 24 | 0.842 | 0.836 | +0.006 [+0.000, +0.014] | inconclusive |
| qwen3-1.7b-thinking | primary | ZebraLogic, logic-trained | 70 | 24 | 0.867 | 0.830 | +0.037 [+0.011, +0.065] | beats |
| qwen3-1.7b-thinking | primary | MATH held-out, no truncated or unparsable outputs | 68 | 18 | 0.439 | 0.376 | +0.064 [+0.042, +0.087] | beats |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH, held-out subject | 280 | 122 | 0.629 | 0.568 | +0.061 [+0.007, +0.114] | inconclusive |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH, familiar subject | 280 | 122 | 0.642 | 0.583 | +0.059 [+0.011, +0.105] | beats |
| qwen3-4b-nonthinking (original allocation) | original allocation | ZebraLogic, MATH-trained | 240 | 101 | 0.633 | 0.547 | +0.086 [+0.042, +0.133] | beats |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH held-out, no truncated or unparsable outputs | 280 | 121 | 0.625 | 0.539 | +0.086 [+0.024, +0.150] | beats |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH, held-out subject | 210 | 110 | 0.619 | 0.532 | +0.087 [+0.026, +0.147] | beats |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH, familiar subject | 210 | 110 | 0.566 | 0.529 | +0.037 [-0.029, +0.104] | inconclusive |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | ZebraLogic, MATH-trained | 260 | 17 | 0.504 | 0.446 | +0.058 [-0.228, +0.338] | inconclusive |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH held-out, no truncated or unparsable outputs | 210 | 110 | 0.621 | 0.530 | +0.091 [+0.031, +0.151] | beats |

## selection

| Configuration | Role | Evaluation | Problems | residual | control | majority | logprob | average | oracle | residual - average | residual - majority | residual - logprob | residual - control | H3 verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-4b-nonthinking | primary | MATH, held-out subject | 861 | 0.692 | 0.679 | 0.735 | 0.650 | 0.650 | 0.856 | +0.042 [+0.023, +0.061] | -0.043 [-0.066, -0.021] | +0.042 [+0.016, +0.066] | +0.013 [-0.007, +0.033] | refuted |
| qwen3-4b-nonthinking | primary | MATH, familiar subject | 861 | 0.693 | 0.671 | 0.735 | 0.650 | 0.650 | 0.856 | +0.044 [+0.024, +0.063] | -0.042 [-0.065, -0.019] | +0.043 [+0.017, +0.067] | +0.022 [-0.001, +0.044] | refuted |
| qwen3-4b-nonthinking | primary | ZebraLogic, MATH-trained | 440 | 0.502 | 0.461 | 0.586 | 0.439 | 0.455 | 0.711 | +0.047 [+0.021, +0.074] | -0.084 [-0.119, -0.050] | +0.064 [+0.027, +0.101] | +0.041 [+0.009, +0.073] | refuted |
| qwen3-4b-nonthinking | primary | ZebraLogic, logic-trained | 440 | 0.555 | 0.511 | 0.586 | 0.439 | 0.455 | 0.711 | +0.099 [+0.070, +0.129] | -0.032 [-0.065, +0.002] | +0.116 [+0.076, +0.156] | +0.043 [+0.014, +0.072] | refuted |
| qwen3-4b-nonthinking | primary | MathArena, MATH-trained | 70 | 0.143 | 0.129 | 0.114 | 0.114 | 0.109 | 0.214 | +0.034 [-0.013, +0.087] | +0.029 [-0.029, +0.086] | +0.029 [-0.043, +0.100] | +0.014 [+0.000, +0.043] | inconclusive |
| qwen3-1.7b-nonthinking | primary | MATH, held-out subject | 861 | 0.547 | 0.527 | 0.604 | 0.513 | 0.496 | 0.751 | +0.051 [+0.029, +0.072] | -0.057 [-0.085, -0.030] | +0.034 [+0.005, +0.063] | +0.020 [-0.007, +0.046] | refuted |
| qwen3-1.7b-nonthinking | primary | MATH, familiar subject | 861 | 0.567 | 0.531 | 0.604 | 0.513 | 0.496 | 0.751 | +0.071 [+0.049, +0.092] | -0.037 [-0.063, -0.012] | +0.053 [+0.026, +0.082] | +0.036 [+0.010, +0.062] | refuted |
| qwen3-1.7b-nonthinking | primary | ZebraLogic, MATH-trained | 260 | 0.181 | 0.188 | 0.200 | 0.196 | 0.189 | 0.223 | -0.008 [-0.023, +0.006] | -0.019 [-0.038, -0.004] | -0.015 [-0.031, -0.004] | -0.008 [-0.019, +0.000] | refuted |
| qwen3-1.7b-nonthinking | primary | ZebraLogic, logic-trained | 260 | 0.196 | 0.200 | 0.200 | 0.196 | 0.189 | 0.223 | +0.007 [-0.011, +0.025] | -0.004 [-0.027, +0.019] | +0.000 [-0.023, +0.023] | -0.004 [-0.020, +0.012] | inconclusive |
| qwen3-1.7b-thinking | primary | MATH, held-out subject | 70 | 0.829 | 0.814 | 0.857 | 0.757 | 0.786 | 0.943 | +0.043 [-0.030, +0.114] | -0.029 [-0.100, +0.043] | +0.071 [-0.014, +0.157] | +0.014 [+0.000, +0.043] | inconclusive |
| qwen3-1.7b-thinking | primary | MATH, familiar subject | 70 | 0.843 | 0.829 | 0.857 | 0.757 | 0.786 | 0.943 | +0.057 [-0.011, +0.123] | -0.014 [-0.071, +0.043] | +0.086 [+0.000, +0.171] | +0.014 [+0.000, +0.043] | inconclusive |
| qwen3-1.7b-thinking | primary | ZebraLogic, MATH-trained | 70 | 0.771 | 0.771 | 0.786 | 0.729 | 0.668 | 0.829 | +0.104 [+0.051, +0.161] | -0.014 [-0.069, +0.029] | +0.043 [-0.014, +0.111] | +0.000 [+0.000, +0.000] | refuted |
| qwen3-1.7b-thinking | primary | ZebraLogic, logic-trained | 70 | 0.800 | 0.800 | 0.786 | 0.729 | 0.668 | 0.829 | +0.132 [+0.076, +0.192] | +0.014 [+0.000, +0.044] | +0.071 [+0.000, +0.147] | +0.000 [+0.000, +0.000] | refuted |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH, held-out subject | 280 | 0.661 | 0.650 | 0.718 | 0.625 | 0.631 | 0.839 | +0.029 [-0.005, +0.062] | -0.057 [-0.096, -0.018] | +0.036 [-0.007, +0.079] | +0.011 [-0.025, +0.046] | refuted |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH, familiar subject | 280 | 0.682 | 0.629 | 0.718 | 0.625 | 0.631 | 0.839 | +0.051 [+0.019, +0.082] | -0.036 [-0.075, +0.004] | +0.057 [+0.018, +0.096] | +0.054 [+0.018, +0.089] | refuted |
| qwen3-4b-nonthinking (original allocation) | original allocation | ZebraLogic, MATH-trained | 240 | 0.550 | 0.546 | 0.633 | 0.487 | 0.505 | 0.729 | +0.045 [+0.010, +0.081] | -0.083 [-0.129, -0.039] | +0.062 [+0.020, +0.109] | +0.004 [-0.030, +0.041] | refuted |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH, held-out subject | 210 | 0.495 | 0.476 | 0.581 | 0.490 | 0.462 | 0.733 | +0.033 [-0.015, +0.080] | -0.086 [-0.143, -0.029] | +0.005 [-0.052, +0.067] | +0.019 [-0.038, +0.076] | refuted |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH, familiar subject | 210 | 0.481 | 0.481 | 0.581 | 0.490 | 0.462 | 0.733 | +0.018 [-0.026, +0.062] | -0.100 [-0.157, -0.043] | -0.010 [-0.067, +0.048] | +0.000 [-0.057, +0.062] | refuted |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | ZebraLogic, MATH-trained | 260 | 0.185 | 0.185 | 0.200 | 0.196 | 0.189 | 0.223 | -0.004 [-0.021, +0.013] | -0.015 [-0.039, +0.008] | -0.012 [-0.034, +0.011] | +0.000 [-0.019, +0.019] | refuted |

## weighted_voting

| Configuration | Role | Evaluation | Majority vote | Control-weighted | Residual-weighted | Residual-weighted - majority | Residual-weighted - control-weighted | Control-weighted - majority |
|---|---|---|---|---|---|---|---|---|
| qwen3-4b-nonthinking | primary | MATH, held-out subject | 0.735 | 0.720 | 0.732 | -0.003 [-0.016, +0.009] | +0.012 [-0.001, +0.024] | -0.015 [-0.028, -0.002] |
| qwen3-4b-nonthinking | primary | MATH, familiar subject | 0.735 | 0.717 | 0.729 | -0.006 [-0.021, +0.009] | +0.013 [-0.001, +0.027] | -0.019 [-0.033, -0.005] |
| qwen3-4b-nonthinking | primary | ZebraLogic, MATH-trained | 0.586 | 0.575 | 0.595 | +0.009 [-0.007, +0.026] | +0.020 [-0.002, +0.044] | -0.011 [-0.036, +0.013] |
| qwen3-4b-nonthinking | primary | ZebraLogic, logic-trained | 0.586 | 0.609 | 0.614 | +0.027 [+0.002, +0.052] | +0.005 [-0.009, +0.018] | +0.023 [+0.000, +0.047] |
| qwen3-4b-nonthinking | primary | MathArena, MATH-trained | 0.114 | 0.143 | 0.129 | +0.014 [+0.000, +0.043] | -0.014 [-0.043, +0.000] | +0.029 [+0.000, +0.071] |
| qwen3-1.7b-nonthinking | primary | MATH, held-out subject | 0.604 | 0.606 | 0.599 | -0.005 [-0.022, +0.013] | -0.007 [-0.023, +0.009] | +0.002 [-0.009, +0.014] |
| qwen3-1.7b-nonthinking | primary | MATH, familiar subject | 0.604 | 0.605 | 0.612 | +0.008 [-0.008, +0.024] | +0.007 [-0.009, +0.023] | +0.001 [-0.010, +0.013] |
| qwen3-1.7b-nonthinking | primary | ZebraLogic, MATH-trained | 0.200 | 0.200 | 0.192 | -0.008 [-0.020, +0.000] | -0.008 [-0.020, +0.000] | +0.000 [+0.000, +0.000] |
| qwen3-1.7b-nonthinking | primary | ZebraLogic, logic-trained | 0.200 | 0.204 | 0.204 | +0.004 [-0.008, +0.016] | +0.000 [-0.011, +0.011] | +0.004 [+0.000, +0.012] |
| qwen3-1.7b-thinking | primary | MATH, held-out subject | 0.857 | 0.857 | 0.857 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| qwen3-1.7b-thinking | primary | MATH, familiar subject | 0.857 | 0.857 | 0.857 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| qwen3-1.7b-thinking | primary | ZebraLogic, MATH-trained | 0.786 | 0.771 | 0.771 | -0.014 [-0.044, +0.000] | +0.000 [+0.000, +0.000] | -0.014 [-0.044, +0.000] |
| qwen3-1.7b-thinking | primary | ZebraLogic, logic-trained | 0.786 | 0.786 | 0.800 | +0.014 [+0.000, +0.044] | +0.014 [+0.000, +0.044] | +0.000 [+0.000, +0.000] |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH, held-out subject | 0.718 | 0.707 | 0.707 | -0.011 [-0.036, +0.011] | +0.000 [-0.021, +0.021] | -0.011 [-0.029, +0.004] |
| qwen3-4b-nonthinking (original allocation) | original allocation | MATH, familiar subject | 0.718 | 0.711 | 0.718 | +0.000 [-0.018, +0.018] | +0.007 [-0.011, +0.025] | -0.007 [-0.032, +0.018] |
| qwen3-4b-nonthinking (original allocation) | original allocation | ZebraLogic, MATH-trained | 0.633 | 0.650 | 0.646 | +0.013 [-0.004, +0.033] | -0.004 [-0.017, +0.009] | +0.017 [+0.004, +0.034] |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH, held-out subject | 0.581 | 0.567 | 0.576 | -0.005 [-0.048, +0.033] | +0.010 [-0.029, +0.048] | -0.014 [-0.043, +0.014] |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | MATH, familiar subject | 0.581 | 0.576 | 0.500 | -0.081 [-0.133, -0.033] | -0.076 [-0.124, -0.033] | -0.005 [-0.033, +0.024] |
| qwen3-1.7b-nonthinking (original allocation) | original allocation | ZebraLogic, MATH-trained | 0.200 | 0.200 | 0.200 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## subjects

| Configuration | Subject | Mixed | Residual | Control | Difference [95% CI] |
|---|---|---|---|---|---|
| qwen3-4b-nonthinking | algebra | 23 | 0.674 | 0.665 | +0.009 [-0.097, +0.107] |
| qwen3-4b-nonthinking | counting_and_probability | 56 | 0.592 | 0.504 | +0.089 [+0.025, +0.155] |
| qwen3-4b-nonthinking | geometry | 53 | 0.696 | 0.581 | +0.114 [+0.051, +0.179] |
| qwen3-4b-nonthinking | intermediate_algebra | 65 | 0.735 | 0.641 | +0.095 [+0.037, +0.153] |
| qwen3-4b-nonthinking | number_theory | 57 | 0.663 | 0.597 | +0.067 [-0.013, +0.148] |
| qwen3-4b-nonthinking | prealgebra | 45 | 0.640 | 0.594 | +0.045 [-0.012, +0.108] |
| qwen3-4b-nonthinking | precalculus | 68 | 0.625 | 0.597 | +0.028 [-0.020, +0.076] |
| qwen3-1.7b-nonthinking | algebra | 55 | 0.711 | 0.643 | +0.067 [-0.031, +0.164] |
| qwen3-1.7b-nonthinking | counting_and_probability | 63 | 0.587 | 0.573 | +0.014 [-0.059, +0.084] |
| qwen3-1.7b-nonthinking | geometry | 64 | 0.672 | 0.557 | +0.115 [+0.042, +0.186] |
| qwen3-1.7b-nonthinking | intermediate_algebra | 66 | 0.701 | 0.651 | +0.050 [-0.008, +0.106] |
| qwen3-1.7b-nonthinking | number_theory | 76 | 0.628 | 0.611 | +0.017 [-0.055, +0.084] |
| qwen3-1.7b-nonthinking | prealgebra | 57 | 0.644 | 0.545 | +0.099 [+0.016, +0.177] |
| qwen3-1.7b-nonthinking | precalculus | 68 | 0.705 | 0.625 | +0.080 [+0.020, +0.141] |
| qwen3-1.7b-thinking | algebra | 1 | 0.500 | 0.167 | +0.333 [+0.333, +0.333] |
| qwen3-1.7b-thinking | counting_and_probability | 5 | 0.790 | 0.564 | +0.226 [+0.033, +0.479] |
| qwen3-1.7b-thinking | geometry | 5 | 0.720 | 0.740 | -0.020 [-0.107, +0.067] |
| qwen3-1.7b-thinking | intermediate_algebra | 7 | 0.626 | 0.571 | +0.055 [+0.000, +0.126] |
| qwen3-1.7b-thinking | number_theory | 1 | 0.429 | 0.286 | +0.143 [+0.143, +0.143] |
| qwen3-1.7b-thinking | prealgebra | 2 | 0.327 | 0.394 | -0.067 [-0.133, +0.000] |
| qwen3-1.7b-thinking | precalculus | 3 | 0.667 | 0.644 | +0.022 [+0.000, +0.067] |

## panel

| Configuration | Domain | N | residual | control | majority | logprob | average | oracle | residual_weighted | control_weighted |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-4b-nonthinking | math | 1 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 |
| qwen3-4b-nonthinking | math | 2 | 0.643 | 0.629 | 0.600 | 0.600 | 0.629 | 0.686 | 0.643 | 0.629 |
| qwen3-4b-nonthinking | math | 4 | 0.657 | 0.629 | 0.671 | 0.671 | 0.646 | 0.829 | 0.671 | 0.671 |
| qwen3-4b-nonthinking | math | 8 | 0.686 | 0.629 | 0.700 | 0.614 | 0.641 | 0.886 | 0.743 | 0.714 |
| qwen3-4b-nonthinking | math | 16 | 0.686 | 0.686 | 0.714 | 0.629 | 0.652 | 0.914 | 0.771 | 0.757 |
| qwen3-4b-nonthinking | logic | 1 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 | 0.243 |
| qwen3-4b-nonthinking | logic | 2 | 0.229 | 0.257 | 0.300 | 0.271 | 0.250 | 0.357 | 0.271 | 0.329 |
| qwen3-4b-nonthinking | logic | 4 | 0.229 | 0.243 | 0.314 | 0.243 | 0.239 | 0.429 | 0.329 | 0.329 |
| qwen3-4b-nonthinking | logic | 8 | 0.300 | 0.300 | 0.429 | 0.257 | 0.259 | 0.557 | 0.414 | 0.429 |
| qwen3-4b-nonthinking | logic | 16 | 0.271 | 0.314 | 0.414 | 0.186 | 0.256 | 0.614 | 0.443 | 0.414 |
| qwen3-1.7b-nonthinking | math | 1 | 0.586 | 0.586 | 0.586 | 0.586 | 0.586 | 0.586 | 0.586 | 0.586 |
| qwen3-1.7b-nonthinking | math | 2 | 0.586 | 0.557 | 0.571 | 0.571 | 0.564 | 0.671 | 0.586 | 0.557 |
| qwen3-1.7b-nonthinking | math | 4 | 0.543 | 0.529 | 0.629 | 0.557 | 0.543 | 0.743 | 0.600 | 0.600 |
| qwen3-1.7b-nonthinking | math | 8 | 0.571 | 0.529 | 0.657 | 0.514 | 0.527 | 0.800 | 0.629 | 0.629 |
| qwen3-1.7b-nonthinking | math | 16 | 0.529 | 0.557 | 0.657 | 0.529 | 0.522 | 0.843 | 0.657 | 0.629 |
| qwen3-1.7b-nonthinking | math | 32 | 0.586 | 0.557 | 0.700 | 0.514 | 0.532 | 0.886 | 0.657 | 0.686 |
| qwen3-1.7b-nonthinking | math | 64 | 0.571 | 0.543 | 0.714 | 0.457 | 0.528 | 0.900 | 0.643 | 0.686 |
| qwen3-1.7b-nonthinking | logic | 1 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 |
| qwen3-1.7b-nonthinking | logic | 2 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 |
| qwen3-1.7b-nonthinking | logic | 4 | 0.014 | 0.014 | 0.014 | 0.014 | 0.007 | 0.014 | 0.014 | 0.014 |
| qwen3-1.7b-nonthinking | logic | 8 | 0.014 | 0.014 | 0.014 | 0.014 | 0.007 | 0.014 | 0.014 | 0.014 |
| qwen3-1.7b-nonthinking | logic | 16 | 0.014 | 0.014 | 0.014 | 0.014 | 0.006 | 0.014 | 0.014 | 0.014 |
| qwen3-1.7b-nonthinking | logic | 32 | 0.014 | 0.014 | 0.014 | 0.014 | 0.008 | 0.014 | 0.014 | 0.014 |
| qwen3-1.7b-nonthinking | logic | 64 | 0.014 | 0.014 | 0.014 | 0.014 | 0.009 | 0.014 | 0.014 | 0.014 |

## cost

| Configuration | Domain | Generation s/problem (8) | State pass s/problem (8) | State share | Control prefix | Residual@8 | Control@prefix | Majority@prefix | Residual@8 - control@prefix | Thinking accuracy | Thinking s/problem |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-4b-nonthinking | math | 99.2 | 7.1 | 0.071 | 8 | 0.686 | 0.629 | 0.700 | +0.057 [-0.014, +0.129] | 0.871 | 166.8 |
| qwen3-4b-nonthinking | logic | 158.8 | 11.6 | 0.073 | 8 | 0.300 | 0.300 | 0.429 | +0.000 [-0.081, +0.085] | 0.857 | 149.6 |
| qwen3-1.7b-nonthinking | math | 36.8 | 2.3 | 0.063 | 8 | 0.571 | 0.529 | 0.657 | +0.043 [-0.057, +0.143] |  |  |
| qwen3-1.7b-nonthinking | logic | 2.7 | 1.2 | 0.444 | 11 | 0.014 | 0.014 | 0.014 | +0.000 [+0.000, +0.000] |  |  |
