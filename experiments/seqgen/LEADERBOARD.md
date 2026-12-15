# seqgen — full-res LOSO (stride 4, land cells), same scorer as experiments/tformer and experiments/idxfit

Every seqgen row is the field-level hybrid **v10 temperature fields + seqgen precipitation fields** (`_Tv10`): the nine
temperature indices are v10's, the six precipitation indices are seqgen's. Controls on the same scorer:
v10 alone (`idxfit_…prqd0.8c0.5x0.3_pen10_n729…s0`) and v10 T + analog v3a P (`analog_lap1.5_n160_ms_same0.1-4_gtb21_cal364_s0`).
pr-6 = mean nNSE of Rx5day, CDD, CWD, R95p, SDII, R10mm. Runs with fewer than 3 folds are not results.

| run | n | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard / typical 126 | 370 | 585 | pr-6 126 / 370 / 585 |
|---|---|---|---|---|---|---|---|---|---|
| v10 alone (control) | 729 | 0.04702 | 0.18145 | 0.21914 | 0.14920 | 0.0382 / 0.0590 | 0.0641 / 0.1938 | 0.0846 / 0.2310 | −0.01107 / +0.00082 / +0.00471 |
| v10 T + analog v3a P (control) | 729 / 160 | 0.04690 | 0.18159 | 0.21906 | 0.14918 | 0.0388 / 0.0589 | 0.0647 / 0.1940 | 0.0850 / 0.2308 | −0.01137 / +0.00118 / +0.00450 |
| `seqgen_lap1.5_k160_cont0.97_anc_qd0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` | 243 | 0.04574 | 0.17998 | 0.21659 | 0.14744 | 0.0369 / 0.0576 | 0.0630 / 0.1921 | 0.0835 / 0.2279 | −0.01427 / −0.00284 / −0.00169 |
| `seqgen_lap1.5_k160_tilt_cont0.97_anc_qd0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` | 243 | 0.04579 | 0.18003 | 0.21669 | 0.14750 | 0.0371 / 0.0577 | 0.0630 / 0.1922 | 0.0837 / 0.2280 | −0.01415 / −0.00272 / −0.00144 |

SSP1-2.6 probes at R 32 (not results; bias iteration only): base 0.03938 (pr-6 −0.03016), `_cont0.9` 0.04067 (−0.02695),
`_cont0.97` 0.04050 (−0.02730), `_cont0.97_anc` 0.0404 (−0.02762), `_regst_cont0.97_anc` 0.04039 (−0.02765).
| `seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v2) | 243 | 0.04581 | 0.18052 | 0.21856 | 0.14830 | 0.0369 / 0.0577 | 0.0640 / 0.1927 | 0.0840 / 0.2303 | −0.01411 / −0.00149 / +0.00324 |

v11 reference pr-6 (coordinator, n729): −0.01090 / +0.00123 / +0.00491. v2 probes on SSP1-2.6 at R 32 (not results):
`_tiltpc_…qa` 0.04046 (pr-6 −0.02747), `_cont0.97_anc_qa…` 0.04056 (−0.02722), `_tiltc_…qa` 0.04051 (−0.02735), v1 0.04040 (−0.02762).
| `seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (v2, one fold — not a result) | 729 | — | — | 0.21903 | — | — | — | 0.0847 / 0.2308 | — / — / +0.00442 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8c0.5x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v3, screen only) | 243 | — | — | 0.21856 | — | — | — | 0.0841 / 0.2303 | — / — / +0.00325 |
| `seqgen_v10ax_bank1950_h1kwarp_ampmsb_tiltpc_cont0.97_anc_prqd0.8c0.5x0.3_tr8_n243_gmtsm21_Tv10_cal364_s0` (v4, screen only) | 243 | — | — | 0.21835 | — | — | — | 0.0842 / 0.2301 | — / — / +0.00273 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v5, screen only) | 243 | — | — | 0.21862 | — | — | — | 0.0843 / 0.2304 | — / — / +0.00339 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10f_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v5f, screen only) | 243 | — | — | 0.21874 | — | — | — | 0.0840 / 0.2305 | — / — / +0.00368 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v5fr, screen only) | 243 | — | — | 0.21875 | — | — | — | 0.0841 / 0.2305 | — / — / +0.00371 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10f_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s1` (v5f seed 1, noise) | 243 | — | — | 0.21876 | — | — | — | 0.0841 / 0.2305 | — / — / +0.00375 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v5fr, SSP3-7.0) | 243 | — | 0.18059 | — | — | — | 0.0637 / 0.1927 | — | — / −0.00133 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (v5fr, one fold — not a result) | 729 | — | — | 0.21927 | — | — | — | 0.0848 / 0.2310 | — / — / +0.00501 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3xl0.5_tr64_n243_gtb21_Tv10_cal364_s0` (v6, screen only) | 243 | — | — | 0.21879 | — | — | — | 0.0846 / 0.2305 | — / — / +0.00381 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (v5fr, SSP3-7.0 at 729) | 729 | — | 0.18113 | — | — | — | 0.0642 / 0.1934 | — | — / +0.00002 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (v5fr, **full LOSO R 729**, v10 T) | 729 | 0.04652 | 0.18113 | 0.21927 | 0.14897 | 0.0374 / 0.0585 | 0.0642 / 0.1934 | 0.0848 / 0.2310 | −0.01232 / +0.00002 / +0.00501 |
| v13 T + v5fr P (field-level hybrid, full LOSO R 729) | 729 | 0.04694 | 0.18167 | 0.22013 | 0.14958 | 0.0426 / 0.0586 | 0.0714 / 0.1934 | 0.0920 / 0.2315 | −0.01232 / +0.00002 / +0.00501 |
| reference v13 (idxfit, n729 s0) | 729 | 0.04749 | 0.18220 | 0.22018 | 0.14996 | 0.0436 / 0.0591 | 0.0716 / 0.1941 | 0.0922 / 0.2316 | −0.01093 / +0.00136 / +0.00513 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_mon_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (v7 mon, screen; v13 T hybrid 0.18130) | 243 | — | 0.18075 | — | — | — | 0.0637 / 0.1930 | — | — / −0.00091 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk1_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (blk1, screen; v13 T hybrid 0.18114) | 243 | — | 0.18060 | — | — | — | 0.0636 / 0.1928 | — | — / −0.00130 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk1sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (blk1sd, screen; v13 T hybrid 0.18171) | 243 | — | 0.18117 | — | — | — | 0.0643 / 0.1935 | — | — / +0.00012 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_monsd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (monsd, screen) | 243 | — | 0.18082 | — | — | — | 0.0638 / 0.1930 | — | — / −0.00075 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk1sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (blk1sd, SSP1-2.6; v13 T hybrid 0.04698) | 243 | 0.04656 | — | — | — | 0.0376 / 0.0585 | — | — | −0.01222 / — / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk1sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (blk1sd SSP3-7.0 at 729; v13 T hybrid 0.18183) | 729 | — | 0.18129 | — | — | — | 0.0644 / 0.1936 | — | — / +0.00042 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (blk3sd, screen; v13 T hybrid 0.18201) | 243 | — | 0.18147 | — | — | — | 0.0644 / 0.1938 | — | — / +0.00087 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk1sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (blk1sd SSP5-8.5 at 729; v13 T hybrid 0.21999) | 729 | — | — | 0.21912 | — | — | — | 0.0849 / 0.2308 | — / — / +0.00464 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s1` (blk3sd seed 1; v13 T hybrid 0.18202) | 243 | — | 0.18148 | — | — | — | 0.0645 / 0.1938 | — | — / +0.00090 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (blk3sd SSP3-7.0 at 729; v13 T hybrid 0.18212) | 729 | — | 0.18158 | — | — | — | 0.0646 / 0.1940 | — | — / +0.00115 / — |
| `seqgen_lap1.5_k254_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (blk3sd K 254; v13 T hybrid 0.18199) | 243 | — | 0.18145 | — | — | — | 0.0644 / 0.1938 | — | — / +0.00082 / — |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (blk3sd SSP5-8.5 at 729; v13 T hybrid 0.22018) | 729 | — | — | 0.21931 | — | — | — | 0.0851 / 0.2311 | — / — / +0.00512 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` (blk3sd, **full LOSO R 729**, v10 T; v13 T hybrid 0.04721 / 0.18212 / 0.22018 = 0.14984) | 729 | 0.04679 | 0.18158 | 0.21931 | 0.14923 | 0.0378 / 0.0588 | 0.0646 / 0.1940 | 0.0851 / 0.2311 | −0.01164 / +0.00115 / +0.00512 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk12sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (blk12sd, whole-year blocks, memory check; blk3sd x0.3 @243 0.046694; v13 T hybrid 0.04706 vs blk3sd 0.04711) | 243 | 0.04664 | — | — | — | 0.0376 / 0.0586 | — | — | −0.01203 / — / — |
