# Data licenses

This repository redistributes problem text and reference answers from three datasets, so that the frozen problem sets can be checked and the analysis reproduced. Each dataset keeps its own license, which is separate from the code. The files below contain its text; everything else in `artifacts/` holds only problem IDs, labels, scores, or summaries.

## MATH

- Source: Hendrycks et al., "Measuring Mathematical Problem Solving With the MATH Dataset" (NeurIPS 2021), through the Hugging Face copy `EleutherAI/hendrycks_math` at revision `21a56338`.
- License: MIT, as stated on the Hugging Face dataset card and in the LICENSE of the original repository, https://github.com/hendrycks/math, which distributes the dataset.
- Files: the MATH rows of `problem-list.jsonl` and `answer-key.jsonl` in `artifacts/main/frozen/` and `artifacts/pilot/frozen/`, and the same two files in each folder of `artifacts/modal/math-expansion-v1/` and in `artifacts/modal/scale-logic-v1/small-math-train/` and `small-math-test/`.

The original MIT License, which applies to that text:

> MIT License
>
> Copyright (c) 2021 Dan Hendrycks
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## MathArena

- Source: MathArena (Balunović et al., 2025), datasets `MathArena/hmmt_nov_2025`, `MathArena/aime_2026`, and `MathArena/hmmt_feb_2026` at pinned revisions. The original problems belong to HMMT and the Mathematical Association of America (MAA).
- License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), https://creativecommons.org/licenses/by-nc-sa/4.0/.
- Files: `artifacts/main/frozen-matharena/problem-list.jsonl` and `answer-key.jsonl`.

These files are shared under CC BY-NC-SA 4.0. They may be used only for non-commercial purposes, must credit MathArena and the contests, and any adapted version must carry the same license. The selection and ordering of problems in these files is this project's; the problem text and answers are unchanged.

## ZebraLogic

- Source: Lin et al., "ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning" (2025), dataset `WildEval/ZebraLogic` (`grid_mode`) at revision `0a473f5a`.
- License: none stated. As of December 11, 2026, no license appears on the Hugging Face cards for `WildEval/ZebraLogic` or `allenai/ZebraLogicBench`, and the only license in the related ZeroEval repository (https://github.com/WildEval/ZeroEval, Apache 2.0) covers its code, not the puzzles. The public dataset is not gated.
- Files: the ZebraLogic rows of `problem-list.jsonl` and `answer-key.jsonl` in `artifacts/main/frozen/` and `artifacts/pilot/frozen/`, and the same two files in `artifacts/modal/scale-logic-v1/large-logic/`.

The puzzles are included unchanged, with credit to their authors, only so that the study can be checked and reproduced. All rights remain with the dataset's authors. If you are one of them and want the puzzle text removed, please open an issue; the study can still be reproduced from the dataset itself by its puzzle IDs.
