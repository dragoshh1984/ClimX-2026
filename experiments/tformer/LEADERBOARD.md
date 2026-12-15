# Transformer solutions — full-res LOSO (stride 4, land cells), seed 0

Baseline `pangolin_s0`: mean 0.0931 ± 0.0769 (126 -0.0127 / 370 0.1244 / 585 0.1677), hard -0.0038, typical 0.0948.
Δ = run − pangolin on the same fold. Incomplete runs (fewer than 3 folds) are not results.

| run | family | query | 126 (Δ) | 370 (Δ) | 585 (Δ) | mean ± sd | hard | typical | loss train / held-out | E* |
|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_T-combined+x_P-analog_lap1.5_n160_ms_gtb21_cal364_s0` | field-level hybrid (temps qdm+shift+κ, pr analog v2) | — | 0.0462 | 0.1806 | 0.2190 | 0.1486 | n/a | n/a | — | — |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat_gmtsm21_cal364_s1` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0435 (+0.0562) | 0.1786 (+0.0542) | 0.2190 (+0.0512) | 0.1470 ± 0.0750 | 0.0608 | 0.1595 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_n729_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0566) | 0.1780 (+0.0536) | 0.2190 (+0.0513) | 0.1470 ± 0.0748 | 0.0600 | 0.1595 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat_gmtsm21_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0434 (+0.0561) | 0.1787 (+0.0543) | 0.2188 (+0.0511) | 0.1470 ± 0.0751 | 0.0609 | 0.1595 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ampdgT_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0566) | 0.1789 (+0.0545) | 0.2180 (+0.0503) | 0.1469 ± 0.0746 | 0.0596 | 0.1596 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ic0.2_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0441 (+0.0568) | 0.1777 (+0.0533) | 0.2187 (+0.0510) | 0.1468 ± 0.0745 | 0.0593 | 0.1594 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gatedfeat_gmtsm21_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0440 (+0.0567) | 0.1777 (+0.0533) | 0.2184 (+0.0507) | 0.1467 ± 0.0745 | 0.0598 | 0.1593 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s1` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0566) | 0.1776 (+0.0532) | 0.2185 (+0.0508) | 0.1467 ± 0.0745 | 0.0594 | 0.1593 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_dfzero0_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0565) | 0.1776 (+0.0533) | 0.2184 (+0.0506) | 0.1466 ± 0.0745 | 0.0592 | 0.1592 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0565) | 0.1776 (+0.0532) | 0.2184 (+0.0507) | 0.1466 ± 0.0745 | 0.0595 | 0.1593 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-rg_gmtsm21_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer-rg | 0.0439 (+0.0565) | 0.1776 (+0.0532) | 0.2184 (+0.0507) | 0.1466 ± 0.0745 | 0.0595 | 0.1593 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_dfapi_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0565) | 0.1776 (+0.0532) | 0.2184 (+0.0507) | 0.1466 ± 0.0745 | 0.0595 | 0.1593 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_prh1.5_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0566) | 0.1774 (+0.0530) | 0.2177 (+0.0500) | 0.1464 ± 0.0743 | 0.0608 | 0.1589 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_shr0.9-0.8_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0436 (+0.0563) | 0.1780 (+0.0536) | 0.2169 (+0.0492) | 0.1461 ± 0.0742 | 0.0597 | 0.1588 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ctr0.5_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0427 (+0.0554) | 0.1774 (+0.0530) | 0.2167 (+0.0490) | 0.1456 ± 0.0745 | 0.0599 | 0.1582 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmt3box2-20-1000_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0407 (+0.0534) | 0.1769 (+0.0526) | 0.2189 (+0.0512) | 0.1455 ± 0.0761 | 0.0587 | 0.1583 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_dfzero_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0434 (+0.0561) | 0.1750 (+0.0507) | 0.2169 (+0.0492) | 0.1451 ± 0.0739 | 0.0578 | 0.1588 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ic0.5_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0421 (+0.0548) | 0.1757 (+0.0513) | 0.2169 (+0.0492) | 0.1449 ± 0.0746 | 0.0572 | 0.1573 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0379 (+0.0505) | 0.1775 (+0.0531) | 0.2183 (+0.0505) | 0.1445 ± 0.0772 | 0.0581 | 0.1574 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ampdg_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0566) | 0.1766 (+0.0522) | 0.2127 (+0.0450) | 0.1444 ± 0.0726 | 0.0561 | 0.1564 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_iw-a0.5_lam30_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0368 (+0.0495) | 0.1763 (+0.0519) | 0.2181 (+0.0503) | 0.1437 ± 0.0775 | 0.0566 | 0.1567 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_h1.5_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0421 (+0.0548) | 0.1748 (+0.0504) | 0.2136 (+0.0459) | 0.1435 ± 0.0734 | 0.0526 | 0.1565 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_iw-a1_lam30_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0361 (+0.0488) | 0.1761 (+0.0517) | 0.2177 (+0.0500) | 0.1433 ± 0.0777 | 0.0562 | 0.1564 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_iwdraw-a0.5_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0375 (+0.0502) | 0.1730 (+0.0486) | 0.2187 (+0.0510) | 0.1431 ± 0.0769 | 0.0594 | 0.1557 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_iwdraw-a1_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0350 (+0.0477) | 0.1595 (+0.0351) | 0.2174 (+0.0496) | 0.1373 ± 0.0761 | 0.0543 | 0.1498 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_iw-a1_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0361 (+0.0488) | 0.1481 (+0.0237) | 0.2177 (+0.0500) | 0.1340 ± 0.0748 | 0.0477 | 0.1466 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_iw-a0.5_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0368 (+0.0495) | 0.1095 (-0.0149) | 0.2181 (+0.0503) | 0.1214 ± 0.0745 | 0.0347 | 0.1336 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | -0.0113 (+0.0013) | 0.1283 (+0.0039) | 0.1700 (+0.0023) | 0.0956 ± 0.0775 | 0.0030 | 0.0969 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_wet_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | -0.0114 (+0.0013) | 0.1282 (+0.0038) | 0.1698 (+0.0021) | 0.0956 ± 0.0775 | 0.0029 | 0.0968 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_doy_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | -0.0115 (+0.0012) | 0.1280 (+0.0036) | 0.1698 (+0.0021) | 0.0954 ± 0.0775 | 0.0028 | 0.0967 | nan / nan | None,None,None |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_doy_wet_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | -0.0115 (+0.0012) | 0.1279 (+0.0035) | 0.1696 (+0.0019) | 0.0954 ± 0.0774 | 0.0028 | 0.0966 | nan / nan | None,None,None |
| `pangolin_qdm_anchor_resid_s0` | qdm+resid | anchor | -0.0125 (+0.0002) | 0.1273 (+0.0029) | 0.1694 (+0.0017) | 0.0948 ± 0.0777 | 0.0015 | 0.0962 | 0.999 / 1.045 | 0,0,0 |
| `pangolin_qdm_cell_resid_s0` | qdm+resid | cell | -0.0125 (+0.0002) | 0.1273 (+0.0029) | 0.1694 (+0.0017) | 0.0948 ± 0.0777 | 0.0015 | 0.0962 | 0.999 / 1.045 | 0,0,0 |
| `pangolin_qdm_region_resid_s0` | qdm+resid | region | -0.0126 (+0.0001) | 0.1273 (+0.0029) | 0.1694 (+0.0017) | 0.0947 ± 0.0778 | 0.0014 | 0.0961 | 0.999 / 1.045 | 1,0,0 |
| `pangolin_qdm_hier_resid_s0` | qdm+resid | hier | -0.0125 (+0.0002) | 0.1229 (-0.0014) | 0.1694 (+0.0017) | 0.0933 ± 0.0772 | 0.0009 | 0.0947 | 0.999 / 1.048 | 1,6,0 |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_doy_wet_histbase_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | -0.0364 (-0.0237) | 0.1043 (-0.0201) | 0.1373 (-0.0304) | 0.0684 ± 0.0753 | -0.0233 | 0.0698 | nan / nan | None,None,None |
| `pangolin_qdm_hier_s0` | qdm | hier | -0.0372 (-0.0245) | 0.0999 (-0.0245) | 0.0708 (-0.0969) | 0.0445 ± 0.0590 | -0.0218 | 0.0474 | 0.645 / 0.775 | 13,6,6 |
| `pangolin_qdm_region_s0` | qdm | region | -0.0441 (-0.0314) | 0.0535 (-0.0709) | 0.1162 (-0.0515) | 0.0418 ± 0.0659 | -0.0237 | 0.0444 | 0.643 / 0.748 | 11,20,3 |
| `pangolin_qdm_cell_s0` | qdm | cell | -0.1052 (-0.0925) | 0.1053 (-0.0191) | 0.0869 (-0.0808) | 0.0290 ± 0.0952 | -0.0327 | 0.0328 | 0.645 / 0.772 | 11,5,6 |
| `pangolin_qdm_anchor_s0` | qdm | anchor | -0.0974 (-0.0847) | 0.0767 (-0.0477) | 0.1049 (-0.0628) | 0.0281 ± 0.0895 | -0.0346 | 0.0342 | 0.646 / 0.765 | 11,5,4 |
| `argen_hier_s0` | gen | hier | -0.3334 (-0.3207) | -0.2379 (-0.3623) | -0.2886 (-0.4563) | -0.2866 ± 0.0390 | -0.3804 | -0.2729 | 4.489 / 4.504 | 30,29,30 |
| `argen_anchor_s0` | gen | anchor | -0.3841 (-0.3714) | -0.2283 (-0.3527) | -0.2922 (-0.4599) | -0.3015 ± 0.0639 | -0.3647 | -0.2839 | 4.486 / 4.501 | 30,29,30 |
| `argen_cell_s0` | gen | cell | -0.3609 (-0.3482) | -0.2542 (-0.3786) | -0.3206 (-0.4883) | -0.3119 ± 0.0440 | -0.3804 | -0.2958 | 4.485 / 4.501 | 29,28,30 |
| `argen_region_s0` | gen | region | -0.3701 (-0.3574) | -0.2716 (-0.3960) | -0.3197 (-0.4874) | -0.3205 ± 0.0402 | -0.3648 | -0.3001 | 4.487 / 4.502 | 30,30,30 |
| `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_lv15_cal364_s0` | qdm+shift | g-g2-gslow-co2-gaer-aer | 0.0439 (+0.0566) | – | – | 0.0439 ± 0.0000 (partial) | 0.0345 | 0.0563 | nan / nan | None |
| `analog_lap1.5_n160_ms_cal364_s0` | gen | lap1.5 | 0.0376 (+0.0503) | – | – | 0.0376 ± 0.0000 (partial) | 0.0332 | 0.0506 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6s_dzm_wm1_jc0.1m0_n337_cal364_s0` | gen | ar3 | 0.0353 (+0.0480) | – | – | 0.0353 ± 0.0000 (partial) | 0.0309 | 0.0481 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm1_jc0.1m0_n337_cal364_s0` | gen | ar3 | 0.0351 (+0.0478) | – | – | 0.0351 ± 0.0000 (partial) | 0.0305 | 0.0478 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm1_jc0.1_n337_cal364_s0` | gen | ar3 | 0.0350 (+0.0477) | – | – | 0.0350 ± 0.0000 (partial) | 0.0317 | 0.0477 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm1_n337_cal364_s0` | gen | ar3 | 0.0345 (+0.0472) | – | – | 0.0345 ± 0.0000 (partial) | 0.0306 | 0.0469 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm2_n337_cal364_s0` | gen | ar3 | 0.0343 (+0.0470) | – | – | 0.0343 ± 0.0000 (partial) | 0.0310 | 0.0466 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_n337_cal364_s0` | gen | ar3 | 0.0342 (+0.0469) | – | – | 0.0342 ± 0.0000 (partial) | 0.0267 | 0.0465 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dz_n337_cal364_s0` | gen | ar3 | 0.0339 (+0.0466) | – | – | 0.0339 ± 0.0000 (partial) | 0.0314 | 0.0461 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_n337_cal364_s0` | gen | ar3 | 0.0339 (+0.0466) | – | – | 0.0339 ± 0.0000 (partial) | 0.0262 | 0.0455 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_n337_cal364_s0` | gen | ar3 | 0.0323 (+0.0450) | – | – | 0.0323 ± 0.0000 (partial) | 0.0249 | 0.0441 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_n337_cal364_s0` | gen | ar3 | 0.0322 (+0.0449) | – | – | 0.0322 ± 0.0000 (partial) | 0.0244 | 0.0441 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_n337_cal364_s0` | gen | ar3 | 0.0312 (+0.0439) | – | – | 0.0312 ± 0.0000 (partial) | 0.0248 | 0.0427 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_av_qdmshiftW_cal364_s0` | gen | ar3 | 0.0296 (+0.0423) | – | – | 0.0296 ± 0.0000 (partial) | 0.0225 | 0.0412 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_qdmshiftW_cal364_s0` | gen | ar3 | 0.0293 (+0.0420) | – | – | 0.0293 ± 0.0000 (partial) | 0.0225 | 0.0408 | nan / nan | None |
| `diffgen_u64_do0.2_e60_k25_n128_qdmshift_cal364_s0` | gen | u64 | 0.0285 (+0.0412) | – | – | 0.0285 ± 0.0000 (partial) | 0.0227 | 0.0421 | nan / nan | None |
| `mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_fm128e30h8ncrt_n200_cal364_s0` | gen | reg | 0.0280 (+0.0407) | – | – | 0.0280 ± 0.0000 (partial) | 0.0213 | 0.0393 | nan / nan | None |
| `mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_n200_cal364_s0` | gen | reg | 0.0272 (+0.0399) | – | – | 0.0272 ± 0.0000 (partial) | 0.0201 | 0.0388 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_qdmshiftT_cal364_s0` | gen | ar3 | 0.0272 (+0.0399) | – | – | 0.0272 ± 0.0000 (partial) | 0.0230 | 0.0386 | nan / nan | None |
| `diffgen_u96_do0.2_e40_k25_n32_qdmshift_cal364_s0` | gen | u96 | 0.0249 (+0.0376) | – | – | 0.0249 ± 0.0000 (partial) | 0.0167 | 0.0383 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tc_qdmshift_cal364_s0` | gen | ar3 | 0.0249 (+0.0376) | – | – | 0.0249 ± 0.0000 (partial) | 0.0019 | 0.0356 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tc_qdmshiftT_cal364_s0` | gen | ar3 | 0.0246 (+0.0373) | – | – | 0.0246 ± 0.0000 (partial) | 0.0162 | 0.0358 | nan / nan | None |
| `diffgen_u64_do0.2_e60_k25_n32_qdmshift_cal364_s0` | gen | u64 | 0.0234 (+0.0361) | – | – | 0.0234 ± 0.0000 (partial) | 0.0174 | 0.0369 | nan / nan | None |
| `mvx_reg_llp_qse_pqsnk90i_stat_mc3_oyd05_txd_ptl_n100_cal364_s0` | gen | reg | 0.0231 (+0.0358) | – | – | 0.0231 ± 0.0000 (partial) | 0.0160 | 0.0336 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_tb_st_qdmshiftC_cal364_s0` | gen | ar3 | 0.0230 (+0.0356) | – | – | 0.0230 ± 0.0000 (partial) | 0.0182 | 0.0335 | nan / nan | None |
| `diffgen_u64_do0.2_e30_k25_n32_qdmshift_cal364_s0` | gen | u64 | 0.0200 (+0.0327) | – | – | 0.0200 ± 0.0000 (partial) | 0.0144 | 0.0337 | nan / nan | None |
| `wgen_ar3_markov_rl_sb_qdmshift_cal364_s0` | gen | ar3 | 0.0192 (+0.0319) | – | – | 0.0192 ± 0.0000 (partial) | -0.0015 | 0.0312 | nan / nan | None |
| `mvx_reg_llp_qse_stat_mc2_txd_n100_cal364_s0` | gen | reg | 0.0182 (+0.0309) | – | – | 0.0182 ± 0.0000 (partial) | 0.0137 | 0.0277 | nan / nan | None |
| `distemu_q31_w15_g-g2_hist1961_gmtsm21_cal364_s0` | gen | q31 | 0.0171 (+0.0298) | – | – | 0.0171 ± 0.0000 (partial) | 0.0231 | 0.0295 | nan / nan | None |
| `wgen_ar3_markov_rl_qdmshift_cal364_s0` | gen | ar3 | 0.0167 (+0.0294) | – | – | 0.0167 ± 0.0000 (partial) | -0.0006 | 0.0279 | nan / nan | None |
| `diffgen_u64_do0.2_e15_k25_n32_qdmshift_cal364_s0` | gen | u64 | 0.0137 (+0.0264) | – | – | 0.0137 ± 0.0000 (partial) | 0.0098 | 0.0283 | nan / nan | None |
| `wgen_ar3_markov_qdmshift_n240_cal364_s0` | gen | ar3 | 0.0111 (+0.0238) | – | – | 0.0111 ± 0.0000 (partial) | -0.0029 | 0.0210 | nan / nan | None |
| `wgen_ar3_markov_qdmshift_cal364_s0` | gen | ar3 | 0.0101 (+0.0228) | – | – | 0.0101 ± 0.0000 (partial) | -0.0045 | 0.0201 | nan / nan | None |
| `diffgen_u64_e30_k25_n32_qdmshift_cal364_s0` | gen | u64 | 0.0002 (+0.0129) | – | – | 0.0002 ± 0.0000 (partial) | -0.0174 | 0.0148 | nan / nan | None |
| `diffgen_u64_e30_k50_n32_qdmshift_cal364_s0` | gen | u64 | -0.0093 (+0.0034) | – | – | -0.0093 ± 0.0000 (partial) | -0.0298 | 0.0059 | nan / nan | None |
| `wgen_ar3_markov_cal364_s0` | gen | ar3 | -0.0190 (-0.0063) | – | – | -0.0190 ± 0.0000 (partial) | -0.0252 | -0.0050 | nan / nan | None |
| `mvx_reg_llp_qse_stat_n100_cal364_s0` | gen | reg | -0.0289 (-0.0162) | – | – | -0.0289 ± 0.0000 (partial) | -0.0763 | -0.0184 | nan / nan | None |
| `mvx_reg_llp_qsh_stat_n100_cal364_s0` | gen | reg | -0.0801 (-0.0674) | – | – | -0.0801 ± 0.0000 (partial) | -0.1398 | -0.0756 | nan / nan | None |
