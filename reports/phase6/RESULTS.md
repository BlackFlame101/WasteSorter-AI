# Phase 6 statistical evaluation

**Development validation estimates.** Validation informed preprocessing, loss, hyperparameter and checkpoint selection. Seed 42 contributed to exploration. These measurements do not estimate independent final-test performance or account for selection bias.

Model entries show mean ± sample SD across the three training seeds, followed by the 95% evaluation-sample percentile interval. The intervals condition on the observed seeds and checkpoints. The three seeds provide limited information about training variability. Paired intervals are nominal and unadjusted for multiple comparisons. Small differences do not establish superiority.

## trashnet validation

359 images, 359 primary resampling units, 0 multi-image units. Largest unit has 1 image(s). Bootstrap RNG seed 612027.

| Model | accuracy | macro_f1 | weighted_f1 | nll | brier | ece |
| --- | --- | --- | --- | --- | --- | --- |
| WasteCNN | 0.7196 ± 0.0433 [0.6815, 0.7558] | 0.7133 ± 0.0437 [0.6737, 0.7483] | 0.7136 ± 0.0455 [0.6738, 0.7513] | 0.7795 ± 0.1172 [0.6900, 0.8785] | 0.3961 ± 0.0577 [0.3531, 0.4436] | 0.0640 ± 0.0148 [0.0635, 0.1032] |
| MobileNetV3-Small pretrained | 0.9211 ± 0.0080 [0.8988, 0.9434] | 0.9209 ± 0.0078 [0.8985, 0.9427] | 0.9212 ± 0.0080 [0.8988, 0.9433] | 0.2291 ± 0.0430 [0.1790, 0.2809] | 0.1204 ± 0.0208 [0.0927, 0.1484] | 0.0346 ± 0.0154 [0.0343, 0.0561] |
| MobileNetV3-Large pretrained | 0.9369 ± 0.0158 [0.9164, 0.9564] | 0.9366 ± 0.0165 [0.9156, 0.9561] | 0.9367 ± 0.0158 [0.9162, 0.9566] | 0.2117 ± 0.0482 [0.1405, 0.2884] | 0.1016 ± 0.0234 [0.0705, 0.1335] | 0.0344 ± 0.0091 [0.0260, 0.0564] |
| EfficientNet-B0 pretrained | 0.9508 ± 0.0070 [0.9322, 0.9684] | 0.9515 ± 0.0070 [0.9331, 0.9686] | 0.9508 ± 0.0071 [0.9323, 0.9684] | 0.1511 ± 0.0215 [0.1014, 0.2096] | 0.0754 ± 0.0105 [0.0510, 0.1017] | 0.0246 ± 0.0056 [0.0241, 0.0450] |
| MobileNetV3-Small scratch | 0.2061 ± 0.0048 [0.1792, 0.2340] | 0.0684 ± 0.0013 [0.0607, 0.0758] | 0.0705 ± 0.0030 [0.0550, 0.0890] | 1.6093 ± 0.0005 [1.6055, 1.6130] | 0.7999 ± 0.0002 [0.7985, 0.8014] | 0.0046 ± 0.0062 [0.0031, 0.0416] |

### Paired macro F1 differences

| First | Second | Mean difference | Seed SD | 95% CI |
| --- | --- | --- | --- | --- |
| MobileNetV3-Large pretrained | EfficientNet-B0 pretrained | -0.0149 | 0.0185 | [-0.0309, 0.0010] |
| MobileNetV3-Large pretrained | MobileNetV3-Small pretrained | +0.0157 | 0.0240 | [-0.0049, 0.0370] |
| EfficientNet-B0 pretrained | MobileNetV3-Small pretrained | +0.0306 | 0.0115 | [0.0118, 0.0500] |
| MobileNetV3-Small pretrained | WasteCNN | +0.2076 | 0.0394 | [0.1731, 0.2454] |
| MobileNetV3-Large pretrained | WasteCNN | +0.2233 | 0.0581 | [0.1893, 0.2617] |
| EfficientNet-B0 pretrained | WasteCNN | +0.2382 | 0.0397 | [0.2041, 0.2756] |
| MobileNetV3-Small pretrained | MobileNetV3-Small scratch | +0.8525 | 0.0091 | [0.8289, 0.8751] |

### Per-class metrics

| Model | Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| WasteCNN | cardboard | 61 | 0.8657 ± 0.0169 [0.7886, 0.9302] | 0.8798 ± 0.0095 [0.7931, 0.9511] | 0.8727 ± 0.0118 [0.8086, 0.9232] |
| WasteCNN | glass | 75 | 0.6454 ± 0.0546 [0.5535, 0.7307] | 0.7022 ± 0.2160 [0.6235, 0.7747] | 0.6540 ± 0.0876 [0.5781, 0.7178] |
| WasteCNN | metal | 62 | 0.7264 ± 0.1823 [0.6302, 0.8098] | 0.5860 ± 0.1464 [0.4848, 0.6875] | 0.6218 ± 0.0401 [0.5258, 0.7042] |
| WasteCNN | paper | 89 | 0.7294 ± 0.0632 [0.6496, 0.8017] | 0.8390 ± 0.0507 [0.7778, 0.8924] | 0.7785 ± 0.0379 [0.7178, 0.8277] |
| WasteCNN | plastic | 72 | 0.7547 ± 0.1199 [0.6529, 0.8383] | 0.5694 ± 0.1187 [0.4731, 0.6627] | 0.6396 ± 0.0696 [0.5544, 0.7136] |
| MobileNetV3-Small pretrained | cardboard | 61 | 0.9452 ± 0.0236 [0.9054, 0.9766] | 0.9344 ± 0.0164 [0.8733, 0.9831] | 0.9396 ± 0.0121 [0.9012, 0.9695] |
| MobileNetV3-Small pretrained | glass | 75 | 0.9257 ± 0.0331 [0.8757, 0.9660] | 0.9244 ± 0.0278 [0.8725, 0.9674] | 0.9245 ± 0.0131 [0.8894, 0.9569] |
| MobileNetV3-Small pretrained | metal | 62 | 0.9116 ± 0.0508 [0.8606, 0.9587] | 0.9140 ± 0.0246 [0.8525, 0.9688] | 0.9119 ± 0.0185 [0.8699, 0.9499] |
| MobileNetV3-Small pretrained | paper | 89 | 0.9432 ± 0.0168 [0.8953, 0.9799] | 0.9251 ± 0.0519 [0.8781, 0.9660] | 0.9334 ± 0.0251 [0.8978, 0.9616] |
| MobileNetV3-Small pretrained | plastic | 72 | 0.8835 ± 0.0224 [0.8155, 0.9379] | 0.9074 ± 0.0212 [0.8548, 0.9531] | 0.8950 ± 0.0071 [0.8459, 0.9329] |
| MobileNetV3-Large pretrained | cardboard | 61 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 0.9454 ± 0.0379 [0.8908, 0.9867] | 0.9716 ± 0.0202 [0.9417, 0.9932] |
| MobileNetV3-Large pretrained | glass | 75 | 0.8801 ± 0.0420 [0.8194, 0.9319] | 0.9644 ± 0.0077 [0.9234, 0.9954] | 0.9199 ± 0.0201 [0.8803, 0.9525] |
| MobileNetV3-Large pretrained | metal | 62 | 0.9874 ± 0.0109 [0.9673, 1.0000] | 0.8710 ± 0.0645 [0.8000, 0.9357] | 0.9249 ± 0.0409 [0.8817, 0.9615] |
| MobileNetV3-Large pretrained | paper | 89 | 0.9357 ± 0.0108 [0.8874, 0.9761] | 0.9813 ± 0.0130 [0.9598, 0.9968] | 0.9579 ± 0.0115 [0.9293, 0.9813] |
| MobileNetV3-Large pretrained | plastic | 72 | 0.9158 ± 0.0104 [0.8577, 0.9654] | 0.9028 ± 0.0501 [0.8426, 0.9540] | 0.9086 ± 0.0238 [0.8631, 0.9451] |
| EfficientNet-B0 pretrained | cardboard | 61 | 0.9833 ± 0.0164 [0.9615, 1.0000] | 0.9454 ± 0.0189 [0.8856, 0.9899] | 0.9638 ± 0.0050 [0.9291, 0.9887] |
| EfficientNet-B0 pretrained | glass | 75 | 0.9465 ± 0.0111 [0.9074, 0.9774] | 0.9378 ± 0.0385 [0.8945, 0.9744] | 0.9417 ± 0.0155 [0.9108, 0.9670] |
| EfficientNet-B0 pretrained | metal | 62 | 0.9892 ± 0.0186 [0.9727, 1.0000] | 0.9570 ± 0.0186 [0.9123, 0.9936] | 0.9727 ± 0.0095 [0.9463, 0.9922] |
| EfficientNet-B0 pretrained | paper | 89 | 0.9302 ± 0.0242 [0.8777, 0.9720] | 0.9888 ± 0.0112 [0.9749, 1.0000] | 0.9584 ± 0.0076 [0.9272, 0.9809] |
| EfficientNet-B0 pretrained | plastic | 72 | 0.9253 ± 0.0075 [0.8729, 0.9692] | 0.9167 ± 0.0000 [0.8608, 0.9652] | 0.9209 ± 0.0037 [0.8819, 0.9559] |
| MobileNetV3-Small scratch | cardboard | 61 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| MobileNetV3-Small scratch | glass | 75 | 0.1393 ± 0.1206 [0.1114, 0.1672] | 0.6667 ± 0.5774 [0.6667, 0.6667] | 0.2304 ± 0.1995 [0.1909, 0.2673] |
| MobileNetV3-Small scratch | metal | 62 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| MobileNetV3-Small scratch | paper | 89 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| MobileNetV3-Small scratch | plastic | 72 | 0.0669 ± 0.1158 [0.0529, 0.0808] | 0.3333 ± 0.5774 [0.3333, 0.3333] | 0.1114 ± 0.1929 [0.0913, 0.1300] |

### Checkpoint macro F1

| Checkpoint | Macro F1 | 95% CI |
| --- | --- | --- |
| waste_cnn-42 | 0.7487 | [0.7009, 0.7905] |
| waste_cnn-123 | 0.6644 | [0.6137, 0.7103] |
| waste_cnn-2027 | 0.7267 | [0.6796, 0.7679] |
| mobilenet_v3_small_pretrained-42 | 0.9298 | [0.9024, 0.9539] |
| mobilenet_v3_small_pretrained-123 | 0.9173 | [0.8868, 0.9441] |
| mobilenet_v3_small_pretrained-2027 | 0.9155 | [0.8840, 0.9429] |
| mobilenet_v3_large_pretrained-42 | 0.9180 | [0.8894, 0.9459] |
| mobilenet_v3_large_pretrained-123 | 0.9492 | [0.9256, 0.9713] |
| mobilenet_v3_large_pretrained-2027 | 0.9426 | [0.9183, 0.9645] |
| efficientnet_b0_pretrained-42 | 0.9507 | [0.9285, 0.9714] |
| efficientnet_b0_pretrained-123 | 0.9450 | [0.9202, 0.9669] |
| efficientnet_b0_pretrained-2027 | 0.9588 | [0.9375, 0.9777] |
| mobilenet_v3_small_scratch-42 | 0.0668 | [0.0548, 0.0780] |
| mobilenet_v3_small_scratch-123 | 0.0691 | [0.0573, 0.0802] |
| mobilenet_v3_small_scratch-2027 | 0.0691 | [0.0573, 0.0802] |

[Forest plots](forest-trashnet.png) · [Reliability diagrams](reliability-trashnet.png)

## realwaste validation

618 images, 618 primary resampling units, 0 multi-image units. Largest unit has 1 image(s). Bootstrap RNG seed 612028.

| Model | accuracy | macro_f1 | weighted_f1 | nll | brier | ece |
| --- | --- | --- | --- | --- | --- | --- |
| WasteCNN | 0.3015 ± 0.0535 [0.2708, 0.3323] | 0.2302 ± 0.0516 [0.2062, 0.2526] | 0.2472 ± 0.0481 [0.2167, 0.2782] | 4.6156 ± 0.8868 [4.3045, 4.9369] | 1.2145 ± 0.1064 [1.1586, 1.2695] | 0.5478 ± 0.0658 [0.5169, 0.5822] |
| MobileNetV3-Small pretrained | 0.5475 ± 0.0205 [0.5113, 0.5820] | 0.5130 ± 0.0183 [0.4734, 0.5484] | 0.5394 ± 0.0202 [0.5019, 0.5751] | 1.3872 ± 0.1261 [1.2675, 1.5096] | 0.6510 ± 0.0388 [0.6038, 0.7009] | 0.1916 ± 0.0475 [0.1651, 0.2263] |
| MobileNetV3-Large pretrained | 0.5928 ± 0.0308 [0.5588, 0.6251] | 0.5603 ± 0.0321 [0.5229, 0.5941] | 0.5828 ± 0.0261 [0.5452, 0.6163] | 1.4187 ± 0.1540 [1.2774, 1.5685] | 0.6056 ± 0.0455 [0.5561, 0.6577] | 0.2132 ± 0.0279 [0.1875, 0.2465] |
| EfficientNet-B0 pretrained | 0.5593 ± 0.0430 [0.5254, 0.5922] | 0.5362 ± 0.0380 [0.4992, 0.5672] | 0.5606 ± 0.0372 [0.5256, 0.5942] | 1.3360 ± 0.1463 [1.2239, 1.4533] | 0.6294 ± 0.0691 [0.5842, 0.6768] | 0.1986 ± 0.0329 [0.1743, 0.2311] |
| MobileNetV3-Small scratch | 0.1899 ± 0.0934 [0.1710, 0.2093] | 0.0625 ± 0.0253 [0.0567, 0.0680] | 0.0672 ± 0.0601 [0.0564, 0.0786] | 1.6108 ± 0.0013 [1.6077, 1.6141] | 0.8005 ± 0.0005 [0.7993, 0.8018] | 0.0775 ± 0.0069 [0.0538, 0.1007] |

### Paired macro F1 differences

| First | Second | Mean difference | Seed SD | 95% CI |
| --- | --- | --- | --- | --- |
| MobileNetV3-Large pretrained | EfficientNet-B0 pretrained | +0.0241 | 0.0137 | [-0.0033, 0.0541] |
| MobileNetV3-Large pretrained | MobileNetV3-Small pretrained | +0.0473 | 0.0150 | [0.0207, 0.0764] |
| EfficientNet-B0 pretrained | MobileNetV3-Small pretrained | +0.0232 | 0.0199 | [-0.0050, 0.0526] |
| MobileNetV3-Small pretrained | WasteCNN | +0.2828 | 0.0624 | [0.2423, 0.3232] |
| MobileNetV3-Large pretrained | WasteCNN | +0.3301 | 0.0670 | [0.2926, 0.3687] |
| EfficientNet-B0 pretrained | WasteCNN | +0.3060 | 0.0794 | [0.2674, 0.3434] |
| MobileNetV3-Small pretrained | MobileNetV3-Small scratch | +0.4505 | 0.0222 | [0.4119, 0.4863] |

### Per-class metrics

| Model | Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| WasteCNN | cardboard | 92 | 0.7206 ± 0.1485 [0.5871, 0.8409] | 0.2862 ± 0.1646 [0.2145, 0.3569] | 0.3905 ± 0.1914 [0.3053, 0.4636] |
| WasteCNN | glass | 84 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| WasteCNN | metal | 158 | 0.5588 ± 0.4149 [0.0230, 0.7576] | 0.0190 ± 0.0167 [0.0044, 0.0388] | 0.0333 ± 0.0260 [0.0075, 0.0682] |
| WasteCNN | paper | 100 | 0.1792 ± 0.0135 [0.1389, 0.2212] | 0.5300 ± 0.1353 [0.4465, 0.6149] | 0.2640 ± 0.0077 [0.2111, 0.3168] |
| WasteCNN | plastic | 184 | 0.4005 ± 0.0173 [0.3445, 0.4567] | 0.5652 ± 0.1833 [0.5105, 0.6206] | 0.4630 ± 0.0732 [0.4117, 0.5103] |
| MobileNetV3-Small pretrained | cardboard | 92 | 0.4652 ± 0.0849 [0.3690, 0.5608] | 0.4094 ± 0.0724 [0.3200, 0.4963] | 0.4281 ± 0.0318 [0.3431, 0.5055] |
| MobileNetV3-Small pretrained | glass | 84 | 0.4337 ± 0.1066 [0.3286, 0.5375] | 0.3571 ± 0.0546 [0.2681, 0.4498] | 0.3862 ± 0.0591 [0.2947, 0.4698] |
| MobileNetV3-Small pretrained | metal | 158 | 0.5630 ± 0.0414 [0.5013, 0.6219] | 0.7764 ± 0.0531 [0.7192, 0.8362] | 0.6506 ± 0.0072 [0.5980, 0.6993] |
| MobileNetV3-Small pretrained | paper | 100 | 0.6707 ± 0.0575 [0.5705, 0.7700] | 0.4267 ± 0.0404 [0.3402, 0.5146] | 0.5199 ± 0.0318 [0.4320, 0.5991] |
| MobileNetV3-Small pretrained | plastic | 184 | 0.5904 ± 0.0283 [0.5254, 0.6583] | 0.5725 ± 0.0724 [0.5107, 0.6301] | 0.5800 ± 0.0466 [0.5243, 0.6304] |
| MobileNetV3-Large pretrained | cardboard | 92 | 0.5039 ± 0.1963 [0.3976, 0.6071] | 0.3152 ± 0.0474 [0.2302, 0.4074] | 0.3703 ± 0.0362 [0.2804, 0.4580] |
| MobileNetV3-Large pretrained | glass | 84 | 0.5781 ± 0.0492 [0.4759, 0.6789] | 0.4524 ± 0.1237 [0.3629, 0.5385] | 0.4993 ± 0.0835 [0.4135, 0.5761] |
| MobileNetV3-Large pretrained | metal | 158 | 0.5917 ± 0.0340 [0.5282, 0.6539] | 0.7954 ± 0.0256 [0.7461, 0.8465] | 0.6784 ± 0.0299 [0.6256, 0.7275] |
| MobileNetV3-Large pretrained | paper | 100 | 0.6589 ± 0.0223 [0.5746, 0.7410] | 0.6200 ± 0.0500 [0.5454, 0.6958] | 0.6386 ± 0.0369 [0.5708, 0.7022] |
| MobileNetV3-Large pretrained | plastic | 184 | 0.6281 ± 0.0413 [0.5668, 0.6907] | 0.6069 ± 0.0701 [0.5462, 0.6650] | 0.6149 ± 0.0317 [0.5643, 0.6625] |
| EfficientNet-B0 pretrained | cardboard | 92 | 0.3551 ± 0.0873 [0.2805, 0.4313] | 0.4819 ± 0.0724 [0.3929, 0.5704] | 0.3989 ± 0.0413 [0.3237, 0.4672] |
| EfficientNet-B0 pretrained | glass | 84 | 0.5619 ± 0.0257 [0.4502, 0.6756] | 0.3690 ± 0.0315 [0.2811, 0.4553] | 0.4445 ± 0.0203 [0.3543, 0.5253] |
| EfficientNet-B0 pretrained | metal | 158 | 0.6753 ± 0.0463 [0.6093, 0.7389] | 0.6772 ± 0.0713 [0.6152, 0.7396] | 0.6728 ± 0.0157 [0.6201, 0.7228] |
| EfficientNet-B0 pretrained | paper | 100 | 0.6170 ± 0.0260 [0.5254, 0.7049] | 0.5533 ± 0.1531 [0.4762, 0.6250] | 0.5734 ± 0.0850 [0.4975, 0.6390] |
| EfficientNet-B0 pretrained | plastic | 184 | 0.6061 ± 0.0112 [0.5402, 0.6705] | 0.5870 ± 0.1210 [0.5258, 0.6466] | 0.5912 ± 0.0599 [0.5370, 0.6405] |
| MobileNetV3-Small scratch | cardboard | 92 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| MobileNetV3-Small scratch | glass | 84 | 0.0906 ± 0.0785 [0.0734, 0.1079] | 0.6667 ± 0.5774 [0.6667, 0.6667] | 0.1595 ± 0.1382 [0.1322, 0.1857] |
| MobileNetV3-Small scratch | metal | 158 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| MobileNetV3-Small scratch | paper | 100 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| MobileNetV3-Small scratch | plastic | 184 | 0.0992 ± 0.1719 [0.0874, 0.1111] | 0.3333 ± 0.5774 [0.3333, 0.3333] | 0.1530 ± 0.2649 [0.1385, 0.1667] |

### Checkpoint macro F1

| Checkpoint | Macro F1 | 95% CI |
| --- | --- | --- |
| waste_cnn-42 | 0.2600 | [0.2288, 0.2901] |
| waste_cnn-123 | 0.1706 | [0.1443, 0.1970] |
| waste_cnn-2027 | 0.2599 | [0.2310, 0.2870] |
| mobilenet_v3_small_pretrained-42 | 0.5241 | [0.4807, 0.5648] |
| mobilenet_v3_small_pretrained-123 | 0.5230 | [0.4769, 0.5628] |
| mobilenet_v3_small_pretrained-2027 | 0.4918 | [0.4515, 0.5298] |
| mobilenet_v3_large_pretrained-42 | 0.5870 | [0.5444, 0.6273] |
| mobilenet_v3_large_pretrained-123 | 0.5692 | [0.5277, 0.6086] |
| mobilenet_v3_large_pretrained-2027 | 0.5247 | [0.4822, 0.5669] |
| efficientnet_b0_pretrained-42 | 0.5551 | [0.5142, 0.5937] |
| efficientnet_b0_pretrained-123 | 0.5609 | [0.5190, 0.5994] |
| efficientnet_b0_pretrained-2027 | 0.4924 | [0.4501, 0.5305] |
| mobilenet_v3_small_scratch-42 | 0.0918 | [0.0831, 0.1000] |
| mobilenet_v3_small_scratch-123 | 0.0479 | [0.0397, 0.0557] |
| mobilenet_v3_small_scratch-2027 | 0.0479 | [0.0397, 0.0557] |

[Forest plots](forest-realwaste.png) · [Reliability diagrams](reliability-realwaste.png)

## Domain gap

TrashNet minus RealWaste macro F1. Training seeds are matched and validation sets are resampled independently. The scratch control's small gap reflects low scores in both domains.

| Model | Gap ± seed SD [95% CI] |
| --- | --- |
| WasteCNN | 0.4831 ± 0.0143 [0.4379, 0.5251] |
| MobileNetV3-Small pretrained | 0.4079 ± 0.0149 [0.3660, 0.4515] |
| MobileNetV3-Large pretrained | 0.3763 ± 0.0436 [0.3347, 0.4176] |
| EfficientNet-B0 pretrained | 0.4153 ± 0.0446 [0.3784, 0.4562] |
| MobileNetV3-Small scratch | 0.0059 ± 0.0267 [-0.0035, 0.0152] |

[Domain gap forest plot](forest-domain-gap.png)

## Grouping sensitivity

Primary units use frozen confirmed dependency components, including verified object IDs, duplicates or manually confirmed related images. Other photographs are singleton units. Public object identities are incomplete and some confirmed relationships come from visual evidence, so residual dependence and imperfect grouping are possible. Precautionary links are split safeguards and do not verify a shared physical object.

No validation domain contained precautionary links between distinct primary units.

## Scratch control and learning rates

The multi-seed MobileNetV3-Small comparison includes different selected learning rates and realized optimizer updates. It does not isolate the effect of initialization.

| Checkpoint | Backbone LR | Classifier LR | Realized optimizer updates |
| --- | --- | --- | --- |
| mobilenet_v3_small_pretrained-42 | 0.0002 | 0.0002 | 530 |
| mobilenet_v3_small_pretrained-123 | 0.0002 | 0.0002 | 477 |
| mobilenet_v3_small_pretrained-2027 | 0.0002 | 0.0002 | 583 |
| mobilenet_v3_small_scratch-42 | 5e-05 | 5e-05 | 318 |
| mobilenet_v3_small_scratch-123 | 5e-05 | 5e-05 | 318 |
| mobilenet_v3_small_scratch-2027 | 5e-05 | 5e-05 | 318 |

### Original matched-rate Phase 5B.2 control, seed 42

The original single-seed scores use the same nominal learning rate and maximum training budget at each rate. Early stopping changed the realized budget. These original combined validation scores are separate from the Phase 6 multi-seed paired intervals.

| LR | Pretrained F1 | Scratch F1 | Pretrained epochs | Scratch epochs |
| --- | --- | --- | --- | --- |
| 5e-05 | 0.7161 | 0.0793 | 26 | 6 |
| 0.0001 | 0.7164 | 0.0793 | 13 | 6 |
| 0.0002 | 0.7270 | 0.0793 | 10 | 6 |

Full checkpoint intervals, confusion matrices, reliability-bin counts and provenance are in statistics.json. Metric definitions and reproduction commands are in docs/PHASE6.md.
