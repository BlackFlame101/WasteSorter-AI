# Phase 12 public independent evaluation

FP32 test-only inference. Figures report fixed-five-class metrics. Training-seed sample SD and 95% evaluation-sample bootstrap intervals describe different variability. Paired comparisons share draws. Intervals are nominal and unadjusted. Singleton fallback can leave residual dependency.

## trashnet

357 supported photographs, 357 resampling units.

| Configuration | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| waste_cnn | 0.7162 ± 0.0553 [0.6779, 0.7526] | 0.7146 ± 0.0619 [0.6742, 0.7503] | 0.7122 ± 0.0615 [0.6727, 0.7495] |
| mobilenet_v3_small_pretrained | 0.8796 ± 0.0243 [0.8506, 0.9067] | 0.8805 ± 0.0224 [0.8503, 0.9082] | 0.8806 ± 0.0240 [0.8521, 0.9078] |
| mobilenet_v3_large_pretrained | 0.9337 ± 0.0144 [0.9122, 0.9524] | 0.9337 ± 0.0137 [0.9114, 0.9521] | 0.9339 ± 0.0142 [0.9127, 0.9526] |
| efficientnet_b0_pretrained | 0.9486 ± 0.0132 [0.9300, 0.9645] | 0.9490 ± 0.0129 [0.9294, 0.9652] | 0.9486 ± 0.0132 [0.9298, 0.9646] |
| mobilenet_v3_small_scratch | 0.2073 ± 0.0049 [0.1793, 0.2353] | 0.0687 ± 0.0013 [0.0608, 0.0760] | 0.0712 ± 0.0030 [0.0550, 0.0900] |
| waste_cnn-0 | 0.7600 ± 0.0238 [0.7199, 0.8002] | 0.7618 ± 0.0248 [0.7211, 0.8002] | 0.7598 ± 0.0245 [0.7200, 0.8001] |
| waste_cnn-0.1 | 0.6685 ± 0.0319 [0.6265, 0.7096] | 0.6682 ± 0.0378 [0.6263, 0.7057] | 0.6642 ± 0.0338 [0.6218, 0.7062] |
| waste_cnn-0.25 | 0.6769 ± 0.0266 [0.6359, 0.7190] | 0.6781 ± 0.0307 [0.6367, 0.7165] | 0.6735 ± 0.0275 [0.6320, 0.7157] |
| waste_cnn-0.5 | 0.6713 ± 0.0260 [0.6284, 0.7134] | 0.6707 ± 0.0313 [0.6285, 0.7107] | 0.6676 ± 0.0284 [0.6256, 0.7114] |
| mobilenet_v3_large_pretrained-0 | 0.9337 ± 0.0212 [0.9132, 0.9524] | 0.9332 ± 0.0213 [0.9112, 0.9518] | 0.9339 ± 0.0211 [0.9134, 0.9526] |
| mobilenet_v3_large_pretrained-0.1 | 0.9225 ± 0.0065 [0.8982, 0.9449] | 0.9220 ± 0.0070 [0.8968, 0.9446] | 0.9229 ± 0.0062 [0.8993, 0.9454] |
| mobilenet_v3_large_pretrained-0.25 | 0.9272 ± 0.0112 [0.9038, 0.9496] | 0.9268 ± 0.0113 [0.9022, 0.9487] | 0.9274 ± 0.0112 [0.9041, 0.9494] |
| mobilenet_v3_large_pretrained-0.5 | 0.9300 ± 0.0101 [0.9066, 0.9514] | 0.9301 ± 0.0101 [0.9063, 0.9511] | 0.9301 ± 0.0099 [0.9065, 0.9515] |
| deployment | 0.9160 ± — [0.8852, 0.9440] | 0.9155 ± — [0.8854, 0.9437] | 0.9162 ± — [0.8862, 0.9441] |

| Checkpoint | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| waste_cnn-42 | 0.7535 | 0.7573 | 0.7534 |
| waste_cnn-123 | 0.6527 | 0.6436 | 0.6416 |
| waste_cnn-2027 | 0.7423 | 0.7429 | 0.7416 |
| mobilenet_v3_small_pretrained-42 | 0.8936 | 0.8934 | 0.8943 |
| mobilenet_v3_small_pretrained-123 | 0.8515 | 0.8546 | 0.8529 |
| mobilenet_v3_small_pretrained-2027 | 0.8936 | 0.8935 | 0.8947 |
| mobilenet_v3_large_pretrained-42 | 0.9216 | 0.9225 | 0.9222 |
| mobilenet_v3_large_pretrained-123 | 0.9496 | 0.9489 | 0.9496 |
| mobilenet_v3_large_pretrained-2027 | 0.9300 | 0.9296 | 0.9300 |
| efficientnet_b0_pretrained-42 | 0.9384 | 0.9394 | 0.9384 |
| efficientnet_b0_pretrained-123 | 0.9636 | 0.9636 | 0.9636 |
| efficientnet_b0_pretrained-2027 | 0.9440 | 0.9440 | 0.9440 |
| mobilenet_v3_small_scratch-42 | 0.2017 | 0.0671 | 0.0677 |
| mobilenet_v3_small_scratch-123 | 0.2101 | 0.0694 | 0.0729 |
| mobilenet_v3_small_scratch-2027 | 0.2101 | 0.0694 | 0.0729 |
| waste_cnn-42-0 | 0.7871 | 0.7901 | 0.7876 |
| waste_cnn-42-0.1 | 0.6947 | 0.6974 | 0.6897 |
| waste_cnn-42-0.25 | 0.7031 | 0.7053 | 0.6982 |
| waste_cnn-42-0.5 | 0.6891 | 0.6896 | 0.6839 |
| waste_cnn-123-0 | 0.7423 | 0.7441 | 0.7415 |
| waste_cnn-123-0.1 | 0.6331 | 0.6254 | 0.6259 |
| waste_cnn-123-0.25 | 0.6499 | 0.6449 | 0.6439 |
| waste_cnn-123-0.5 | 0.6415 | 0.6345 | 0.6348 |
| waste_cnn-2027-0 | 0.7507 | 0.7512 | 0.7503 |
| waste_cnn-2027-0.1 | 0.6779 | 0.6817 | 0.6771 |
| waste_cnn-2027-0.25 | 0.6779 | 0.6841 | 0.6785 |
| waste_cnn-2027-0.5 | 0.6835 | 0.6879 | 0.6841 |
| mobilenet_v3_large_pretrained-42-0 | 0.9580 | 0.9575 | 0.9580 |
| mobilenet_v3_large_pretrained-42-0.1 | 0.9188 | 0.9181 | 0.9195 |
| mobilenet_v3_large_pretrained-42-0.25 | 0.9160 | 0.9155 | 0.9162 |
| mobilenet_v3_large_pretrained-42-0.5 | 0.9216 | 0.9221 | 0.9217 |
| mobilenet_v3_large_pretrained-123-0 | 0.9188 | 0.9177 | 0.9190 |
| mobilenet_v3_large_pretrained-123-0.1 | 0.9188 | 0.9179 | 0.9191 |
| mobilenet_v3_large_pretrained-123-0.25 | 0.9384 | 0.9381 | 0.9386 |
| mobilenet_v3_large_pretrained-123-0.5 | 0.9272 | 0.9269 | 0.9274 |
| mobilenet_v3_large_pretrained-2027-0 | 0.9244 | 0.9245 | 0.9248 |
| mobilenet_v3_large_pretrained-2027-0.1 | 0.9300 | 0.9301 | 0.9300 |
| mobilenet_v3_large_pretrained-2027-0.25 | 0.9272 | 0.9267 | 0.9274 |
| mobilenet_v3_large_pretrained-2027-0.5 | 0.9412 | 0.9414 | 0.9410 |
| deployment | 0.9160 | 0.9155 | 0.9162 |

| Paired macro F1 difference | First minus second |
| --- | --- |
| mobilenet_v3_large_pretrained vs efficientnet_b0_pretrained | -0.0153 ± 0.0014 [-0.0334, 0.0012] |
| mobilenet_v3_large_pretrained vs mobilenet_v3_small_pretrained | 0.0532 ± 0.0358 [0.0304, 0.0775] |
| efficientnet_b0_pretrained vs mobilenet_v3_small_pretrained | 0.0685 ± 0.0352 [0.0467, 0.0912] |
| mobilenet_v3_small_pretrained vs waste_cnn | 0.1659 ± 0.0398 [0.1294, 0.2057] |
| mobilenet_v3_large_pretrained vs waste_cnn | 0.2191 ± 0.0755 [0.1826, 0.2578] |
| efficientnet_b0_pretrained vs waste_cnn | 0.2344 ± 0.0748 [0.1985, 0.2737] |
| mobilenet_v3_small_pretrained vs mobilenet_v3_small_scratch | 0.8118 ± 0.0231 [0.7801, 0.8402] |
| waste_cnn-0 vs waste_cnn | 0.0472 ± 0.0478 [0.0269, 0.0690] |
| waste_cnn-0.1 vs waste_cnn | -0.0464 ± 0.0245 [-0.0746, -0.0177] |
| waste_cnn-0.1 vs waste_cnn-0 | -0.0937 ± 0.0246 [-0.1252, -0.0636] |
| waste_cnn-0.25 vs waste_cnn | -0.0365 ± 0.0329 [-0.0651, -0.0079] |
| waste_cnn-0.25 vs waste_cnn-0 | -0.0837 ± 0.0161 [-0.1144, -0.0535] |
| waste_cnn-0.5 vs waste_cnn | -0.0439 ± 0.0308 [-0.0734, -0.0135] |
| waste_cnn-0.5 vs waste_cnn-0 | -0.0912 ± 0.0245 [-0.1234, -0.0595] |
| mobilenet_v3_large_pretrained-0 vs mobilenet_v3_large_pretrained | -0.0005 ± 0.0333 [-0.0115, 0.0108] |
| mobilenet_v3_large_pretrained-0.1 vs mobilenet_v3_large_pretrained | -0.0117 ± 0.0170 [-0.0303, 0.0057] |
| mobilenet_v3_large_pretrained-0.1 vs mobilenet_v3_large_pretrained-0 | -0.0112 ± 0.0246 [-0.0294, 0.0051] |
| mobilenet_v3_large_pretrained-0.25 vs mobilenet_v3_large_pretrained | -0.0069 ± 0.0040 [-0.0237, 0.0097] |
| mobilenet_v3_large_pretrained-0.25 vs mobilenet_v3_large_pretrained-0 | -0.0065 ± 0.0321 [-0.0245, 0.0109] |
| mobilenet_v3_large_pretrained-0.5 vs mobilenet_v3_large_pretrained | -0.0036 ± 0.0172 [-0.0233, 0.0169] |
| mobilenet_v3_large_pretrained-0.5 vs mobilenet_v3_large_pretrained-0 | -0.0031 ± 0.0282 [-0.0221, 0.0161] |

Deployment validation macro F1 0.9380, independent test 0.9155. Validation reflected AMP during checkpoint selection and test inference uses FP32.

| Checkpoint | Policy | nll | ece | brier | correct_retention | supported_coverage | accepted_accuracy | accepted_macro_f1 | unknown_rejection | unknown_false_acceptance | Unknown below 30% | Retention below 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| waste_cnn-42 | C0 | 0.7329 | 0.0539 | 0.3717 | 0.9071 | 0.8683 | 0.7871 | 0.7874 | 0.2500 | 0.7500 | True | True |
| waste_cnn-42 | C1 | 0.7206 | 0.0644 | 0.3725 | 0.9033 | 0.8599 | 0.7915 | 0.7937 | 0.2604 | 0.7396 | True | True |
| waste_cnn-42 | C2 | 1.4777 | 0.5208 | 0.7446 | 0.8996 | 0.8543 | 0.7934 | 0.7966 | 0.3542 | 0.6458 | False | True |
| deployment | C0 | 0.2179 | 0.0342 | 0.1096 | 0.9908 | 0.9664 | 0.9391 | 0.9384 | 0.3333 | 0.6667 | False | False |
| deployment | C1 | 0.2149 | 0.0397 | 0.1093 | 0.9939 | 0.9720 | 0.9366 | 0.9358 | 0.3333 | 0.6667 | False | False |
| deployment | C2 | 0.2191 | 0.0403 | 0.1106 | 0.9939 | 0.9748 | 0.9339 | 0.9332 | 0.3333 | 0.6667 | False | False |

| Checkpoint | Policy | Unknown category | Count | Rejection |
| --- | --- | --- | --- | --- |
| waste_cnn-42 | C0 | ambiguous / trash | 96 | 0.2500 |
| waste_cnn-42 | C1 | ambiguous / trash | 96 | 0.2604 |
| waste_cnn-42 | C2 | ambiguous / trash | 96 | 0.3542 |
| deployment | C0 | ambiguous / trash | 96 | 0.3333 |
| deployment | C1 | ambiguous / trash | 96 | 0.3333 |
| deployment | C2 | ambiguous / trash | 96 | 0.3333 |

## realwaste

927 supported photographs, 927 resampling units.

| Configuration | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| waste_cnn | 0.2898 ± 0.0417 [0.2657, 0.3143] | 0.2261 ± 0.0387 [0.2059, 0.2463] | 0.2419 ± 0.0386 [0.2169, 0.2670] |
| mobilenet_v3_small_pretrained | 0.5437 ± 0.0084 [0.5171, 0.5696] | 0.5105 ± 0.0109 [0.4818, 0.5370] | 0.5336 ± 0.0092 [0.5062, 0.5606] |
| mobilenet_v3_large_pretrained | 0.5983 ± 0.0229 [0.5717, 0.6246] | 0.5745 ± 0.0225 [0.5448, 0.6018] | 0.5896 ± 0.0207 [0.5614, 0.6171] |
| efficientnet_b0_pretrained | 0.5462 ± 0.0443 [0.5196, 0.5725] | 0.5192 ± 0.0425 [0.4910, 0.5459] | 0.5459 ± 0.0423 [0.5192, 0.5730] |
| mobilenet_v3_small_scratch | 0.1899 ± 0.0934 [0.1748, 0.2053] | 0.0625 ± 0.0253 [0.0580, 0.0669] | 0.0672 ± 0.0601 [0.0589, 0.0765] |
| waste_cnn-0 | 0.2931 ± 0.0109 [0.2668, 0.3215] | 0.2098 ± 0.0216 [0.1884, 0.2320] | 0.2343 ± 0.0162 [0.2076, 0.2626] |
| waste_cnn-0.1 | 0.3484 ± 0.0406 [0.3229, 0.3740] | 0.3150 ± 0.0435 [0.2904, 0.3380] | 0.3457 ± 0.0461 [0.3183, 0.3727] |
| waste_cnn-0.25 | 0.3628 ± 0.0418 [0.3376, 0.3884] | 0.3154 ± 0.0356 [0.2923, 0.3366] | 0.3505 ± 0.0418 [0.3235, 0.3774] |
| waste_cnn-0.5 | 0.3693 ± 0.0402 [0.3434, 0.3963] | 0.3197 ± 0.0374 [0.2958, 0.3414] | 0.3554 ± 0.0421 [0.3271, 0.3832] |
| mobilenet_v3_large_pretrained-0 | 0.5901 ± 0.0286 [0.5642, 0.6171] | 0.5682 ± 0.0267 [0.5395, 0.5955] | 0.5826 ± 0.0243 [0.5551, 0.6105] |
| mobilenet_v3_large_pretrained-0.1 | 0.7418 ± 0.0144 [0.7181, 0.7641] | 0.7307 ± 0.0204 [0.7056, 0.7542] | 0.7397 ± 0.0162 [0.7158, 0.7624] |
| mobilenet_v3_large_pretrained-0.25 | 0.7889 ± 0.0312 [0.7663, 0.8098] | 0.7835 ± 0.0341 [0.7592, 0.8049] | 0.7883 ± 0.0315 [0.7657, 0.8097] |
| mobilenet_v3_large_pretrained-0.5 | 0.7907 ± 0.0308 [0.7677, 0.8116] | 0.7783 ± 0.0354 [0.7540, 0.7999] | 0.7874 ± 0.0334 [0.7640, 0.8089] |
| deployment | 0.8166 ± — [0.7918, 0.8393] | 0.8150 ± — [0.7879, 0.8387] | 0.8167 ± — [0.7922, 0.8402] |

| Checkpoint | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| waste_cnn-42 | 0.2945 | 0.2539 | 0.2657 |
| waste_cnn-123 | 0.2460 | 0.1819 | 0.1974 |
| waste_cnn-2027 | 0.3290 | 0.2426 | 0.2626 |
| mobilenet_v3_small_pretrained-42 | 0.5491 | 0.5177 | 0.5399 |
| mobilenet_v3_small_pretrained-123 | 0.5480 | 0.5159 | 0.5378 |
| mobilenet_v3_small_pretrained-2027 | 0.5340 | 0.4979 | 0.5231 |
| mobilenet_v3_large_pretrained-42 | 0.6246 | 0.5991 | 0.6132 |
| mobilenet_v3_large_pretrained-123 | 0.5879 | 0.5694 | 0.5808 |
| mobilenet_v3_large_pretrained-2027 | 0.5825 | 0.5551 | 0.5749 |
| efficientnet_b0_pretrained-42 | 0.5836 | 0.5609 | 0.5824 |
| efficientnet_b0_pretrained-123 | 0.5577 | 0.5209 | 0.5558 |
| efficientnet_b0_pretrained-2027 | 0.4973 | 0.4758 | 0.4995 |
| mobilenet_v3_small_scratch-42 | 0.2977 | 0.0918 | 0.1366 |
| mobilenet_v3_small_scratch-123 | 0.1359 | 0.0479 | 0.0325 |
| mobilenet_v3_small_scratch-2027 | 0.1359 | 0.0479 | 0.0325 |
| waste_cnn-42-0 | 0.2945 | 0.2150 | 0.2390 |
| waste_cnn-42-0.1 | 0.3840 | 0.3365 | 0.3878 |
| waste_cnn-42-0.25 | 0.3991 | 0.3352 | 0.3884 |
| waste_cnn-42-0.5 | 0.3991 | 0.3444 | 0.3938 |
| waste_cnn-123-0 | 0.2816 | 0.1861 | 0.2163 |
| waste_cnn-123-0.1 | 0.3042 | 0.2650 | 0.2965 |
| waste_cnn-123-0.25 | 0.3172 | 0.2743 | 0.3056 |
| waste_cnn-123-0.5 | 0.3236 | 0.2766 | 0.3104 |
| waste_cnn-2027-0 | 0.3031 | 0.2283 | 0.2476 |
| waste_cnn-2027-0.1 | 0.3571 | 0.3435 | 0.3529 |
| waste_cnn-2027-0.25 | 0.3722 | 0.3367 | 0.3574 |
| waste_cnn-2027-0.5 | 0.3851 | 0.3380 | 0.3619 |
| mobilenet_v3_large_pretrained-42-0 | 0.6192 | 0.5984 | 0.6094 |
| mobilenet_v3_large_pretrained-42-0.1 | 0.7584 | 0.7541 | 0.7583 |
| mobilenet_v3_large_pretrained-42-0.25 | 0.8166 | 0.8150 | 0.8167 |
| mobilenet_v3_large_pretrained-42-0.5 | 0.8209 | 0.8116 | 0.8189 |
| mobilenet_v3_large_pretrained-123-0 | 0.5620 | 0.5478 | 0.5621 |
| mobilenet_v3_large_pretrained-123-0.1 | 0.7346 | 0.7172 | 0.7315 |
| mobilenet_v3_large_pretrained-123-0.25 | 0.7551 | 0.7474 | 0.7544 |
| mobilenet_v3_large_pretrained-123-0.5 | 0.7918 | 0.7822 | 0.7910 |
| mobilenet_v3_large_pretrained-2027-0 | 0.5890 | 0.5583 | 0.5763 |
| mobilenet_v3_large_pretrained-2027-0.1 | 0.7325 | 0.7206 | 0.7292 |
| mobilenet_v3_large_pretrained-2027-0.25 | 0.7950 | 0.7880 | 0.7938 |
| mobilenet_v3_large_pretrained-2027-0.5 | 0.7594 | 0.7412 | 0.7523 |
| deployment | 0.8166 | 0.8150 | 0.8167 |

| Paired macro F1 difference | First minus second |
| --- | --- |
| mobilenet_v3_large_pretrained vs efficientnet_b0_pretrained | 0.0553 ± 0.0213 [0.0322, 0.0792] |
| mobilenet_v3_large_pretrained vs mobilenet_v3_small_pretrained | 0.0640 ± 0.0152 [0.0413, 0.0864] |
| efficientnet_b0_pretrained vs mobilenet_v3_small_pretrained | 0.0087 ± 0.0328 [-0.0147, 0.0332] |
| mobilenet_v3_small_pretrained vs waste_cnn | 0.2844 ± 0.0432 [0.2528, 0.3162] |
| mobilenet_v3_large_pretrained vs waste_cnn | 0.3484 ± 0.0376 [0.3177, 0.3788] |
| efficientnet_b0_pretrained vs waste_cnn | 0.2931 ± 0.0542 [0.2620, 0.3244] |
| mobilenet_v3_small_pretrained vs mobilenet_v3_small_scratch | 0.4480 ± 0.0211 [0.4189, 0.4750] |
| waste_cnn-0 vs waste_cnn | -0.0163 ± 0.0216 [-0.0257, -0.0068] |
| waste_cnn-0.1 vs waste_cnn | 0.0889 ± 0.0104 [0.0662, 0.1103] |
| waste_cnn-0.1 vs waste_cnn-0 | 0.1052 ± 0.0230 [0.0822, 0.1278] |
| waste_cnn-0.25 vs waste_cnn | 0.0893 ± 0.0070 [0.0688, 0.1100] |
| waste_cnn-0.25 vs waste_cnn-0 | 0.1056 ± 0.0161 [0.0843, 0.1262] |
| waste_cnn-0.5 vs waste_cnn | 0.0936 ± 0.0026 [0.0734, 0.1134] |
| waste_cnn-0.5 vs waste_cnn-0 | 0.1099 ± 0.0194 [0.0885, 0.1298] |
| mobilenet_v3_large_pretrained-0 vs mobilenet_v3_large_pretrained | -0.0063 ± 0.0133 [-0.0189, 0.0066] |
| mobilenet_v3_large_pretrained-0.1 vs mobilenet_v3_large_pretrained | 0.1561 ± 0.0089 [0.1318, 0.1795] |
| mobilenet_v3_large_pretrained-0.1 vs mobilenet_v3_large_pretrained-0 | 0.1625 ± 0.0069 [0.1382, 0.1859] |
| mobilenet_v3_large_pretrained-0.25 vs mobilenet_v3_large_pretrained | 0.2090 ± 0.0281 [0.1820, 0.2353] |
| mobilenet_v3_large_pretrained-0.25 vs mobilenet_v3_large_pretrained-0 | 0.2153 ± 0.0152 [0.1886, 0.2411] |
| mobilenet_v3_large_pretrained-0.5 vs mobilenet_v3_large_pretrained | 0.2038 ± 0.0153 [0.1747, 0.2314] |
| mobilenet_v3_large_pretrained-0.5 vs mobilenet_v3_large_pretrained-0 | 0.2102 ± 0.0258 [0.1809, 0.2366] |

Deployment validation macro F1 0.8093, independent test 0.8150. Validation reflected AMP during checkpoint selection and test inference uses FP32.

| Checkpoint | Policy | nll | ece | brier | correct_retention | supported_coverage | accepted_accuracy | accepted_macro_f1 | unknown_rejection | unknown_false_acceptance | Unknown below 30% | Retention below 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| waste_cnn-42 | C0 | 5.5095 | 0.5907 | 1.2642 | 0.9451 | 0.9515 | 0.2925 | 0.2524 | 0.0095 | 0.9905 | True | True |
| waste_cnn-42 | C1 | 4.4855 | 0.5617 | 1.2262 | 0.9524 | 0.9579 | 0.2928 | 0.2513 | 0.0086 | 0.9914 | True | False |
| waste_cnn-42 | C2 | 1.5867 | 0.0495 | 0.7907 | 0.9817 | 0.9720 | 0.2974 | 0.2580 | 0.0026 | 0.9974 | True | False |
| deployment | C0 | 0.5468 | 0.0501 | 0.2782 | 0.9326 | 0.8910 | 0.8547 | 0.8552 | 0.2883 | 0.7117 | True | True |
| deployment | C1 | 0.5337 | 0.0302 | 0.2758 | 0.9300 | 0.8921 | 0.8513 | 0.8518 | 0.2943 | 0.7057 | True | True |
| deployment | C2 | 0.5332 | 0.0377 | 0.2762 | 0.9273 | 0.8857 | 0.8551 | 0.8558 | 0.3193 | 0.6807 | False | True |

| Checkpoint | Policy | Unknown category | Count | Rejection |
| --- | --- | --- | --- | --- |
| waste_cnn-42 | C0 | unsupported / Textile Trash | 223 | 0.0135 |
| waste_cnn-42 | C0 | ambiguous / Miscellaneous Trash | 346 | 0.0029 |
| waste_cnn-42 | C0 | unsupported / Vegetation | 305 | 0.0164 |
| waste_cnn-42 | C0 | unsupported / Food Organics | 288 | 0.0069 |
| waste_cnn-42 | C1 | unsupported / Textile Trash | 223 | 0.0135 |
| waste_cnn-42 | C1 | ambiguous / Miscellaneous Trash | 346 | 0.0000 |
| waste_cnn-42 | C1 | unsupported / Vegetation | 305 | 0.0164 |
| waste_cnn-42 | C1 | unsupported / Food Organics | 288 | 0.0069 |
| waste_cnn-42 | C2 | unsupported / Textile Trash | 223 | 0.0045 |
| waste_cnn-42 | C2 | ambiguous / Miscellaneous Trash | 346 | 0.0000 |
| waste_cnn-42 | C2 | unsupported / Vegetation | 305 | 0.0066 |
| waste_cnn-42 | C2 | unsupported / Food Organics | 288 | 0.0000 |
| deployment | C0 | unsupported / Textile Trash | 223 | 0.3049 |
| deployment | C0 | ambiguous / Miscellaneous Trash | 346 | 0.2486 |
| deployment | C0 | unsupported / Vegetation | 305 | 0.3344 |
| deployment | C0 | unsupported / Food Organics | 288 | 0.2743 |
| deployment | C1 | unsupported / Textile Trash | 223 | 0.3139 |
| deployment | C1 | ambiguous / Miscellaneous Trash | 346 | 0.2572 |
| deployment | C1 | unsupported / Vegetation | 305 | 0.3443 |
| deployment | C1 | unsupported / Food Organics | 288 | 0.2708 |
| deployment | C2 | unsupported / Textile Trash | 223 | 0.3049 |
| deployment | C2 | ambiguous / Miscellaneous Trash | 346 | 0.2919 |
| deployment | C2 | unsupported / Vegetation | 305 | 0.3836 |
| deployment | C2 | unsupported / Food Organics | 288 | 0.2951 |

## TrashNet minus RealWaste macro F1

| Configuration | Gap |
| --- | --- |
| waste_cnn | 0.4885 ± 0.0233 [0.4432, 0.5303] |
| mobilenet_v3_small_pretrained | 0.3700 ± 0.0289 [0.3323, 0.4076] |
| mobilenet_v3_large_pretrained | 0.3592 ± 0.0311 [0.3248, 0.3938] |
| efficientnet_b0_pretrained | 0.4298 ± 0.0462 [0.3988, 0.4624] |
| mobilenet_v3_small_scratch | 0.0062 ± 0.0267 [-0.0028, 0.0152] |
| waste_cnn-0 | 0.5520 ± 0.0266 [0.5057, 0.5956] |
| waste_cnn-0.1 | 0.3532 ± 0.0130 [0.3058, 0.3987] |
| waste_cnn-0.25 | 0.3627 ± 0.0132 [0.3153, 0.4093] |
| waste_cnn-0.5 | 0.3510 ± 0.0064 [0.3039, 0.3975] |
| mobilenet_v3_large_pretrained-0 | 0.3650 ± 0.0055 [0.3306, 0.3987] |
| mobilenet_v3_large_pretrained-0.1 | 0.1914 ± 0.0242 [0.1574, 0.2244] |
| mobilenet_v3_large_pretrained-0.25 | 0.1433 ± 0.0453 [0.1109, 0.1763] |
| mobilenet_v3_large_pretrained-0.5 | 0.1518 ± 0.0453 [0.1201, 0.1844] |
| deployment | 0.1004 ± — [0.0622, 0.1382] |

## Pooled rejection

| Checkpoint | Policy | nll | ece | brier | correct_retention | supported_coverage | accepted_accuracy | accepted_macro_f1 | unknown_rejection | unknown_false_acceptance | Unknown below 30% | Retention below 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| waste_cnn-42 | C0 | 4.1814 | 0.4295 | 1.0160 | 0.9262 | 0.9283 | 0.4211 | 0.4279 | 0.0278 | 0.9722 | True | True |
| waste_cnn-42 | C1 | 3.4387 | 0.3973 | 0.9888 | 0.9280 | 0.9307 | 0.4209 | 0.4270 | 0.0278 | 0.9722 | True | True |
| waste_cnn-42 | C2 | 1.5564 | 0.1806 | 0.7779 | 0.9410 | 0.9393 | 0.4229 | 0.4316 | 0.0294 | 0.9706 | True | True |
| deployment | C0 | 0.4553 | 0.0351 | 0.2313 | 0.9502 | 0.9120 | 0.8796 | 0.8825 | 0.2917 | 0.7083 | True | False |
| deployment | C1 | 0.4451 | 0.0211 | 0.2295 | 0.9493 | 0.9143 | 0.8765 | 0.8793 | 0.2973 | 0.7027 | True | True |
| deployment | C2 | 0.4458 | 0.0274 | 0.2302 | 0.9474 | 0.9104 | 0.8785 | 0.8815 | 0.3203 | 0.6797 | False | True |

| Checkpoint | Policy | Unknown category | Count | Rejection |
| --- | --- | --- | --- | --- |
| waste_cnn-42 | C0 | ambiguous / trash | 96 | 0.2500 |
| waste_cnn-42 | C0 | unsupported / Textile Trash | 223 | 0.0135 |
| waste_cnn-42 | C0 | ambiguous / Miscellaneous Trash | 346 | 0.0029 |
| waste_cnn-42 | C0 | unsupported / Vegetation | 305 | 0.0164 |
| waste_cnn-42 | C0 | unsupported / Food Organics | 288 | 0.0069 |
| waste_cnn-42 | C1 | ambiguous / trash | 96 | 0.2604 |
| waste_cnn-42 | C1 | unsupported / Textile Trash | 223 | 0.0135 |
| waste_cnn-42 | C1 | ambiguous / Miscellaneous Trash | 346 | 0.0000 |
| waste_cnn-42 | C1 | unsupported / Vegetation | 305 | 0.0164 |
| waste_cnn-42 | C1 | unsupported / Food Organics | 288 | 0.0069 |
| waste_cnn-42 | C2 | ambiguous / trash | 96 | 0.3542 |
| waste_cnn-42 | C2 | unsupported / Textile Trash | 223 | 0.0045 |
| waste_cnn-42 | C2 | ambiguous / Miscellaneous Trash | 346 | 0.0000 |
| waste_cnn-42 | C2 | unsupported / Vegetation | 305 | 0.0066 |
| waste_cnn-42 | C2 | unsupported / Food Organics | 288 | 0.0000 |
| deployment | C0 | ambiguous / trash | 96 | 0.3333 |
| deployment | C0 | unsupported / Textile Trash | 223 | 0.3049 |
| deployment | C0 | ambiguous / Miscellaneous Trash | 346 | 0.2486 |
| deployment | C0 | unsupported / Vegetation | 305 | 0.3344 |
| deployment | C0 | unsupported / Food Organics | 288 | 0.2743 |
| deployment | C1 | ambiguous / trash | 96 | 0.3333 |
| deployment | C1 | unsupported / Textile Trash | 223 | 0.3139 |
| deployment | C1 | ambiguous / Miscellaneous Trash | 346 | 0.2572 |
| deployment | C1 | unsupported / Vegetation | 305 | 0.3443 |
| deployment | C1 | unsupported / Food Organics | 288 | 0.2708 |
| deployment | C2 | ambiguous / trash | 96 | 0.3333 |
| deployment | C2 | unsupported / Textile Trash | 223 | 0.3049 |
| deployment | C2 | ambiguous / Miscellaneous Trash | 346 | 0.2919 |
| deployment | C2 | unsupported / Vegetation | 305 | 0.3836 |
| deployment | C2 | unsupported / Food Organics | 288 | 0.2951 |

## Failure examples

| Domain | Case | Actual/category | Predicted | Confidence | Overlay |
| --- | --- | --- | --- | --- | --- |
| trashnet | glass-plastic | plastic | glass | 0.9895 | [View](gradcam/trashnet-glass-plastic.jpg) |
| trashnet | paper-cardboard | paper | cardboard | 0.9862 | [View](gradcam/trashnet-paper-cardboard.jpg) |
| trashnet | confident-error | paper | plastic | 0.9470 | [View](gradcam/trashnet-confident-error.jpg) |
| trashnet | ambiguous | trash | plastic | 0.9881 | [View](gradcam/trashnet-ambiguous.jpg) |
| realwaste | paper-cardboard | Paper | cardboard | 0.9985 | [View](gradcam/realwaste-paper-cardboard.jpg) |
| realwaste | confident-error | Metal | plastic | 0.9946 | [View](gradcam/realwaste-confident-error.jpg) |
| realwaste | glass-plastic | Glass | plastic | 0.9809 | [View](gradcam/realwaste-glass-plastic.jpg) |
| realwaste | ambiguous | Miscellaneous Trash | plastic | 0.9947 | [View](gradcam/realwaste-ambiguous.jpg) |
| realwaste | unsupported | Textile Trash | metal | 0.9917 | [View](gradcam/realwaste-unsupported.jpg) |

The inspected RealWaste glass-to-plastic error shows a translucent shard with labels and bright edges. Its overlay covers the shard and label area. The paper-to-cardboard example is a brown bag with folded and partly self-occluded edges; its overlay covers the bag body and folds. The metal-to-plastic example is circular, shown face-on, with little side-wall detail and activation spilling onto the nearby background. The accepted textile example highlights its fibers despite a metal prediction. These cases suggest examining visible material texture, reflections, lighting, crop and background as possible confounders. The images cannot isolate their individual effects.

Grad-CAM highlights locations associated with a class score. Reflection, transparency, crumpling, occlusion, background, and lighting may alter the visible cues. The selected examples are illustrative and provide no causal or prevalence estimate. The scratch MobileNet was a collapsed matched-rate control during development. Its accuracy and gap should be interpreted in that context.

Full per-class metrics and all confusion matrices are in the statistics JSON. All aligned per-image logits are available in the corresponding predictions directory.
