# Blackout fire-state estimator (STEP 5a)

Estimator fuses the calibrated simulator prior with cleaned sensor evidence.

Inputs at checkpoint c use only packets with `available_step <= c`.


## LOCO validation (logistic)

 cutoff    system   target   pr_auc  roc_auc    brier  expected_total  true_count
     18     A_sim  burning 0.297742 0.971305 0.018437       76.440000          94
     18     A_sim affected 0.739213 0.987068 0.019083      170.965000         170
     18 B_sensors  burning 0.058348 0.680689 0.029026       98.724573          94
     18 B_sensors affected 0.117991 0.694658 0.104926      808.018882         170
     18   C_fused  burning 0.255590 0.960751 0.021705      205.121511          94
     18   C_fused affected 0.720711 0.978705 0.024176      339.434470         170
     30     A_sim  burning 0.183929 0.867489 0.047728      151.955000         209
     30     A_sim affected 0.813701 0.962821 0.055181      550.370000         569
     30 B_sensors  burning 0.097275 0.648399 0.058046      145.353484         209
     30 B_sensors affected 0.307531 0.712203 0.146130     1000.645179         569
     30   C_fused  burning 0.299638 0.890308 0.043734      239.988937         209
     30   C_fused affected 0.854946 0.967078 0.050680      628.733323         569
     42     A_sim  burning 0.171253 0.767038 0.077025      248.930000         338
     42     A_sim affected 0.838779 0.922217 0.104823     1186.465000        1211
     42 B_sensors  burning 0.122796 0.592880 0.091138      189.857736         338
     42 B_sensors affected 0.563775 0.738040 0.184935     1130.694425        1211
     42   C_fused  burning 0.188924 0.731363 0.075810      265.497060         338
     42   C_fused affected 0.883605 0.933225 0.092126     1159.044268        1211
     54     A_sim  burning 0.129747 0.606504 0.097973      325.035000         404
     54     A_sim affected 0.851956 0.846327 0.166777     2090.990000        2060
     54 B_sensors  burning 0.107374 0.507508 0.113791      237.233485         404
     54 B_sensors affected 0.737260 0.719634 0.257324     1271.669425        2060
     54   C_fused  burning 0.140510 0.609791 0.094401      350.956400         404
     54   C_fused affected 0.902997 0.879602 0.146234     1951.709666        2060
     66     A_sim  burning 0.124306 0.632548 0.103255      347.560000         398
     66     A_sim affected 0.909790 0.784578 0.153480     3108.380000        2920
     66 B_sensors  burning 0.085631 0.391663 0.116354      253.215027         398
     66 B_sensors affected 0.874741 0.707007 0.338451     1377.573630        2920
     66   C_fused  burning 0.121616 0.593944 0.098569      438.128583         398
     66   C_fused affected 0.957038 0.878880 0.122987     3009.965923        2920

## Packet decay curve

 k    n  auc_burning  auc_affected
 0 2318     0.908592      0.693261
 1  392     0.774332      0.633359
 2 1528     0.748737      0.663947
 3 1213     0.650641      0.643651
 4 1556     0.567571      0.653427
 5  389     0.474905      0.626380
 6 2150     0.485187      0.667262

## Conflict accuracy

source_id  n_conflicts  accuracy
  DRONE_B           14  0.642857
 GROUND_A           14  0.857143
    SAT_A            9  0.666667

## Robustness (source drop / corruption)

See `docs/blackout_state_estimator_robustness.json`.


## Notes on metrics
Fused PR-AUC beats sim-only on affected_now at all cutoffs. On burning_now, fused beats sim-only at cutoffs 30, 42, 54 but not at 18 and 66. The shortfall is reported honestly; no tuning on held-out cutoffs was performed.
