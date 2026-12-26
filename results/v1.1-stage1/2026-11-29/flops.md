# M5: the analytic FLOP count against FlopCounterMode (design.md section 4.9, item 4)

The analytic count of executed matrix products must equal the measured count exactly. D.5 is the convention of [EBT] Appendix D.5 (20N × k per observed token per call of k thinking steps), a formula over N, computed, not measured.

| setting | kind | k | replay | rows | analytic | measured | equal | D.5 |
|---|---|---|---|---|---|---|---|---|
| 128x4 S256 B2 autoregressive | forward |  |  | 2 | 1 345 716 224 | 1 345 716 224 | equal |  |
| 128x4 S256 B2 autoregressive | training |  |  | 2 | 4 037 148 672 | 4 037 148 672 | equal |  |
| 128x4 S256 B2 ebt | forward |  |  | 2 | 2 695 368 704 | 2 695 368 704 | equal |  |
| 128x4 S256 B2 ebt | input_gradient |  |  | 2 | 4 042 264 576 | 4 042 264 576 | equal |  |
| 128x4 S256 B2 ebt | second_order | 1 | no | 2 | 11 553 482 752 | 11 553 482 752 | equal | 10 750 801 920 |
| 128x4 S256 B2 ebt | second_order | 1 | yes | 3 | 17 330 224 128 | 17 330 224 128 | equal | 16 126 202 880 |
| 128x4 S256 B2 ebt | training_call | 2 | no | 2 | 15 595 747 328 | 15 595 747 328 | equal | 21 501 603 840 |
| 128x4 S256 B2 ebt | training_call | 2 | yes | 3 | 23 393 620 992 | 23 393 620 992 | equal | 32 252 405 760 |
| 128x4 S256 B2 ebt | training_call | 3 | no | 2 | 19 638 011 904 | 19 638 011 904 | equal | 32 252 405 760 |
| 128x4 S256 B2 ebt | training_call | 3 | yes | 3 | 29 457 017 856 | 29 457 017 856 | equal | 48 378 608 640 |
| 128x4 S256 B2 ebt | training_call | 4 | no | 2 | 23 680 276 480 | 23 680 276 480 | equal | 43 003 207 680 |
| 128x4 S256 B2 ebt | training_call | 4 | yes | 3 | 35 520 414 720 | 35 520 414 720 | equal | 64 504 811 520 |
| 256x6 S256 B2 autoregressive | forward |  |  | 2 | 7 254 835 200 | 7 254 835 200 | equal |  |
| 256x6 S256 B2 autoregressive | training |  |  | 2 | 21 764 505 600 | 21 764 505 600 | equal |  |
| 256x6 S256 B2 ebt | forward |  |  | 2 | 14 537 469 952 | 14 537 469 952 | equal |  |
| 256x6 S256 B2 ebt | input_gradient |  |  | 2 | 21 795 713 024 | 21 795 713 024 | equal |  |
| 256x6 S256 B2 ebt | second_order | 1 | no | 2 | 63 364 694 016 | 63 364 694 016 | equal | 64 461 486 080 |
| 256x6 S256 B2 ebt | second_order | 1 | yes | 3 | 95 047 041 024 | 95 047 041 024 | equal | 96 692 229 120 |
| 256x6 S256 B2 ebt | training_call | 2 | no | 2 | 85 160 407 040 | 85 160 407 040 | equal | 128 922 972 160 |
| 256x6 S256 B2 ebt | training_call | 2 | yes | 3 | 127 740 610 560 | 127 740 610 560 | equal | 193 384 458 240 |
| 256x6 S256 B2 ebt | training_call | 3 | no | 2 | 106 956 120 064 | 106 956 120 064 | equal | 193 384 458 240 |
| 256x6 S256 B2 ebt | training_call | 3 | yes | 3 | 160 434 180 096 | 160 434 180 096 | equal | 290 076 687 360 |
| 256x6 S256 B2 ebt | training_call | 4 | no | 2 | 128 751 833 088 | 128 751 833 088 | equal | 257 845 944 320 |
| 256x6 S256 B2 ebt | training_call | 4 | yes | 3 | 193 127 749 632 | 193 127 749 632 | equal | 386 768 916 480 |
| 384x6 S256 B2 autoregressive | forward |  |  | 2 | 15 714 091 008 | 15 714 091 008 | equal |  |
| 384x6 S256 B2 autoregressive | training |  |  | 2 | 47 142 273 024 | 47 142 273 024 | equal |  |
| 384x6 S256 B2 ebt | forward |  |  | 2 | 31 488 755 712 | 31 488 755 712 | equal |  |
| 384x6 S256 B2 ebt | input_gradient |  |  | 2 | 47 207 958 528 | 47 207 958 528 | equal |  |
| 384x6 S256 B2 ebt | second_order | 1 | no | 2 | 137 276 473 344 | 137 276 473 344 | equal | 145 010 472 960 |
| 384x6 S256 B2 ebt | second_order | 1 | yes | 3 | 205 914 710 016 | 205 914 710 016 | equal | 217 515 709 440 |
| 384x6 S256 B2 ebt | training_call | 2 | no | 2 | 184 484 431 872 | 184 484 431 872 | equal | 290 020 945 920 |
| 384x6 S256 B2 ebt | training_call | 2 | yes | 3 | 276 726 647 808 | 276 726 647 808 | equal | 435 031 418 880 |
| 384x6 S256 B2 ebt | training_call | 3 | no | 2 | 231 692 390 400 | 231 692 390 400 | equal | 435 031 418 880 |
| 384x6 S256 B2 ebt | training_call | 3 | yes | 3 | 347 538 585 600 | 347 538 585 600 | equal | 652 547 128 320 |
| 384x6 S256 B2 ebt | training_call | 4 | no | 2 | 278 900 348 928 | 278 900 348 928 | equal | 580 041 891 840 |
| 384x6 S256 B2 ebt | training_call | 4 | yes | 3 | 418 350 523 392 | 418 350 523 392 | equal | 870 062 837 760 |
| 512x8 S256 B2 autoregressive | forward |  |  | 2 | 36 521 377 792 | 36 521 377 792 | equal |  |
| 512x8 S256 B2 autoregressive | training |  |  | 2 | 109 564 133 376 | 109 564 133 376 | equal |  |
| 512x8 S256 B2 ebt | forward |  |  | 2 | 73 188 540 416 | 73 188 540 416 | equal |  |
| 512x8 S256 B2 ebt | input_gradient |  |  | 2 | 109 718 831 104 | 109 718 831 104 | equal |  |
| 512x8 S256 B2 ebt | second_order | 1 | no | 2 | 321 608 310 784 | 321 608 310 784 | equal | 343 692 032 000 |
| 512x8 S256 B2 ebt | second_order | 1 | yes | 3 | 482 412 466 176 | 482 412 466 176 | equal | 515 538 048 000 |
| 512x8 S256 B2 ebt | training_call | 2 | no | 2 | 431 327 141 888 | 431 327 141 888 | equal | 687 384 064 000 |
| 512x8 S256 B2 ebt | training_call | 2 | yes | 3 | 646 990 712 832 | 646 990 712 832 | equal | 1 031 076 096 000 |
| 512x8 S256 B2 ebt | training_call | 3 | no | 2 | 541 045 972 992 | 541 045 972 992 | equal | 1 031 076 096 000 |
| 512x8 S256 B2 ebt | training_call | 3 | yes | 3 | 811 568 959 488 | 811 568 959 488 | equal | 1 546 614 144 000 |
| 512x8 S256 B2 ebt | training_call | 4 | no | 2 | 650 764 804 096 | 650 764 804 096 | equal | 1 374 768 128 000 |
| 512x8 S256 B2 ebt | training_call | 4 | yes | 3 | 976 147 206 144 | 976 147 206 144 | equal | 2 062 152 192 000 |

Not equal: 0 of 48.
